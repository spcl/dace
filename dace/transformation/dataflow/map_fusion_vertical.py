# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import collections
import copy
import itertools
import warnings
from collections.abc import Collection, Iterable
from collections.abc import Set as AbstractSet
from typing import (
    Any,
)

import dace
from dace import data, dtypes, properties, subsets, symbolic, transformation
from dace import graphlib as nx
from dace.ordered import OrderedSet
from dace.sdfg import SDFG, SDFGState, dealias, graph, nodes, propagation
from dace.sdfg.analysis import cfg as cfg_analysis
from dace.sdfg.state import BreakBlock, ContinueBlock, ControlFlowRegion, LoopRegion, ReturnBlock, SymbolResolver
from dace.sdfg.type_inference import infer_expr_type
from dace.sdfg.utils import data_in_edges
from dace.transformation import helpers
from dace.transformation.dataflow import map_fusion_helper as mfhelper


@properties.make_properties
class MapFusionVertical(transformation.SingleStateTransformation):
    """Implements the vertical Map fusion transformation.

    The transformation will match the pattern `MapExit -> (A) -> MapEntry`, i.e., two Maps that have
    a linear dependency with one another.
    From a high level perspective it will remove the MapExit node of the first and the MapEntry node
    of the second Map. It will then rewire and modify the Memlets such that the data flow bypasses the
    intermediate node. For this a new intermediate node will be created, which is much smaller because
    it has no longer to store the whole output of the first Map, but only the data that is produced by
    a single iteration of the first Map. The transformation will then remove the old intermediate.
    Thus by merging the two Maps together the transformation will reduce the memory footprint. It is
    important that it is not always possible to fully remove the intermediate node. For example the
    data might be used somewhere else. In this case the intermediate will become an output of the Map.

    An example would be the following:
    ```python
    for i in range(N):
        T[i] = foo(A[i])
    for j in range(N):
        B[j] = bar(T[j])
    ```
    which would be translated into:
    ```python
    for i in range(N):
        temp: scalar = foo(A[i])
        B[i] = bar(temp)
    ```

    The checks that two Maps can be fused are quite involved, however, they essentially check:
    * If the two Maps cover the same iteration space, essentially have the same start, stop and
        iteration , see `find_parameter_remapping()`.
    * Furthermore, they verify if the new fused Map did not introduce read write conflict,
        essentially it tests if the data is pointwise, i.e., what is read is also written,
        see `has_read_write_dependency()`.
    * Then it will examine the intermediate data. This will essentially test if the data that
        is needed by a single iteration of the second Map is produced by a single iteration of
        the first Map, see `partition_first_outputs()`.

    By default `strict_dataflow` is enabled. In this mode the transformation is more conservative.
    The main difference is, that it will not adjust the subsets of the intermediate, i.e., turning
    an array with shape `(1, 1, 1, 1)` into a scalar. Furthermore, shared intermediates, see
    `partition_first_outputs()` will only be created if the data is not referred downstream in
    the dataflow.

    In order to determine if an intermediate can be removed or has to be kept, it is in general
    necessary to scan the whole SDFG, which is the default behaviour. There are two ways to
    speed this up. The first way is to use the transformation inside a pipeline, which includes
    the `FindSingleUseData` analysis pass, see note below. If the result of the pass is present
    then the transformation will use it  to determine if a intermediate can be removed.
    The second way is to specify `assume_always_shared`, which instruct the transformation to
    assume that the intermediate is shared, i.e., will become an output of the fused Map.
    The downside of this is, that dead dataflow, i.e., writes that are not needed, are generated.

    :param only_inner_maps: Only match Maps that are internal, i.e., inside another Map.
    :param only_toplevel_maps: Only consider Maps that are at the top.
    :param strict_dataflow: Which dataflow mode should be used, see above.
    :param assume_always_shared: Handle all intermediate nodes as if they were classified as
        "shared", see `partition_first_outputs()` for more.
    :param require_exclusive_intermediates: If `True` then the transformation will only apply
        if all intermediates are "exclusive", i.e., can be removed, see `partition_first_outputs()`.
    :param require_all_intermediates: If `True` then the transformation will only apply if
        all outputs of the first Map are intermediate, i.e., are consumed by the second Map.
    :param consolidate_edges_only_if_not_extending: If `True` the transformation will only
        consolidate edges if this does not lead to an extension of the subset.
    :param never_consolidate_edges: If `False`, the default, the function will never
        try to consolidate the edges. Thus Maps might have multiple connectors that
        goes to the same AccessNode.

    :note: This transformation modifies more nodes than it matches.
    :note: Because of [issue#1911](https://github.com/spcl/dace/issues/1911) the `can_be_applied()`
        can not use the pipeline result and will thus scan the whole SDFG. The `FuseMaps`
        pass is not affected by this.
    :note: `require_exclusive_intermediates` means that all intermediates, i.e., AccessNodes
        connecting the first and second Maps, can be removed, outputs of the first Map that
        are not consumed by the first Map are not considered. However, it means that also
        non-transients are also affected. See `partition_first_outputs()`.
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

        # See comment in `is_shared_data()` for more information.
        # NOTE: The sole reason why we allow to pass it as an (undocumented, kw-only argument)
        #   is that we can specify it in `apply_to()` calls, were `require_exclusive_intermediates`
        #   is `True`.
        # NOTE: `_pipeline_result` will take precedence over this value.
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
        # A configuration error belongs to the constructor; reporting it from `can_be_applied()`
        #  would turn it into a matcher crash.
        if self.only_inner_maps and self.only_toplevel_maps:
            raise ValueError(
                "Only one of `only_inner_maps` and `only_toplevel_maps` is allowed per MapFusionVertical instance."
            )

    @classmethod
    def expressions(cls) -> Any:
        return [dace.sdfg.utils.node_path_graph(cls.first_map_exit, cls.array, cls.second_map_entry)]

    @staticmethod
    def _second_map_is_seeded_reduction(graph: dace.SDFGState, map_exit: nodes.MapExit) -> bool:
        """Whether ``map_exit`` has a connector whose IN edge carries a WCR but whose
        OUT (copy-out) edge does not.

        This is the shape produced by ``LoopToReduce``'s seeded privatized
        accumulator (``_priv_*``): the per-iteration accumulate is the WCR IN edge,
        while the OUT edge is a plain ``wcr=None`` copy-out of the completed,
        seed-initialized result. Vertically fusing a producer INTO such a consumer
        runs ``propagate_memlets_map_scope`` (in ``apply``), which re-derives the OUT
        edge's WCR from its IN edge -- silently turning the copy-out into a live
        accumulate and thereby promoting the per-iteration accumulator into a running
        one across any enclosing scope (e.g. a reduction nested in a parallel outer
        map becomes a cross-iteration sum).

        NOT WIRED. The call in ``can_be_applied_impl`` was dropped in 53ae31594 (a WIP
        commit whose own message says it was not reviewed) and this is now dead code. It
        cannot simply be restored: the test above matches the shape of ANY reduction whose
        copy-out is plain, e.g. the ``out[0] += lsum`` of an inner product, not only
        ``LoopToReduce``'s seeded accumulator. Restoring it verbatim refuses the
        producer-into-reduction fusion that ``test_fusion_with_empty_memlet`` both expects
        and verifies numerically, and refused nothing at all on the polybench and tsvc_2_5
        corpora. Narrowing it to the seeded accumulator, or deleting it, needs a
        reproduction of the miscompile described above; neither has one yet.
        """
        for oedge in graph.out_edges(map_exit):
            if oedge.data is None or oedge.data.wcr is not None:
                continue
            src_conn = oedge.src_conn
            if not src_conn or not src_conn.startswith("OUT_"):
                continue
            in_conn = "IN_" + src_conn[4:]
            for iedge in graph.in_edges_by_connector(map_exit, in_conn):
                if iedge.data is not None and iedge.data.wcr is not None:
                    return True
        return False

    @staticmethod
    def tiled_producer_subset(
        producer_edges: list[graph.MultiConnectorEdge[dace.Memlet]],
        facts: symbolic.Facts,
    ) -> subsets.Range | None:
        """The per-iteration footprint several producers together write into an intermediate.

        Multiple producers reach one ``IN_`` connector of the first MapExit when a Map body
        writes an intermediate in pieces (``T[i, 0]`` from one Tasklet, ``T[i, 1]`` from the
        next). The reduced intermediate has to hold all of them, so it is sized from the
        bounding box rather than from any single producer.

        The box is only usable when the producers TILE it -- no hole and no overlap -- which
        equal volumes establish: a hole would leave a consumer reading an element this Map
        never wrote, and an overlap means two producers race for one element.

        :param producer_edges: The edges entering the MapExit connector, at least one.
        :param facts: The facts that hold where the producers write.
        :returns: The bounding box, or ``None`` when the producers do not tile it.
        """
        subset: subsets.Range | None = None
        volume = 0
        for edge in producer_edges:
            # The box is sized with `size()` further down, which only a `Range` offers, so a
            #  producer writing a `SubsetUnion` has no box to tile and is refused here rather
            #  than raising deeper in.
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
        """Nodes that an intermediate's ordering-only IN edges keep before the second Map.

        An empty Memlet is a happens-before edge, not a data edge (see :meth:`dace.Memlet.is_empty`),
        so the path ``u -> intermediate -> second_map_entry`` ordered ``u`` before the second Map.
        Fusion turns the intermediate into an OUTPUT of the fused Map, which reverses that path and
        leaves the constraint carrying nothing -- cg's zero-fill of ``p`` then floats past the Map
        that writes ``p`` and every later iterate is NaN. :meth:`apply` re-anchors them on the
        surviving entry.

        :param state: The state that holds both Maps.
        :param first_map_exit: Exit of the producer Map; it never constrains itself.
        :param intermediates: The exclusive and shared intermediate edges.
        :returns: Sources of those ordering edges, in insertion order.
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
        """Tests if the matched Maps can be merged serially, see `can_be_applied_impl()`.

        Matching must never crash, not even on a malformed or half-rewritten state, so this
        wrapper is the outermost safety net for what the structural guards inside can still
        not rule out cheaply -- `SDFGState.scope_dict()` raises for a cycle anywhere in the
        state, even one completely disjoint from the matched Maps. What it catches is reported
        so a swallowed defect stays visible, and `apply()` is deliberately NOT wrapped: an
        `apply()` that raises after this returned `True` is a real bug in the matcher.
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
        """Tests if the matched Maps can be merged serially.

        The two Maps are mergeable iff:
        * Checks general requirements, see `can_topologically_be_fused()`.
        * Tests if there are read write dependencies.
        * Tests if the decomposition exists.
        """
        # NOTE: The after this point it is not legal to access the matched nodes
        first_map_exit: nodes.MapExit = self.first_map_exit
        second_map_entry: nodes.MapEntry = self.second_map_entry
        if not isinstance(first_map_exit, nodes.MapExit) or not isinstance(second_map_entry, nodes.MapEntry):
            return False
        if not isinstance(self.array, nodes.AccessNode):
            return False

        # A match another transformation of the same round invalidated names nodes that are no
        #  longer in the state; every scope lookup below would then raise instead of refusing.
        # The cached dict is only read here: `scope_dict()` copies it per call.
        scope = graph._scope_dict_toparent_cached
        if scope is None:
            scope = graph.scope_dict()
        if first_map_exit not in scope or second_map_entry not in scope or self.array not in scope:
            return False
        first_map_entry: nodes.MapEntry = scope[first_map_exit]
        if not isinstance(first_map_entry, nodes.MapEntry):
            return False
        if isinstance(self.array.desc(sdfg), dace.data.NonMaterial):
            return False

        # Check the structural properties of the Maps. The function will return
        #  the `dict` that describes how the parameters must be renamed (for caching)
        #  or `None` if the maps can not be structurally fused. It comes before the scope walks
        #  below because it refuses the majority of candidates; `scope` is this probe's own, so
        #  it need not be read again.
        param_repl = mfhelper.can_topologically_be_fused(
            first_map_entry=first_map_entry,
            second_map_entry=second_map_entry,
            graph=graph,
            sdfg=sdfg,
            only_inner_maps=self.only_inner_maps,
            only_toplevel_maps=self.only_toplevel_maps,
            scope=scope,
            # Two axes over one range are told apart by how both Maps index the intermediate (`T[j, i]` of `T[i, j]`)
            preferred=mfhelper.intermediate_index_pairs(graph, first_map_exit, self.array, second_map_entry),
        )
        if param_repl is None:
            return False

        second_map_exit: nodes.MapExit | None = mfhelper.safe_exit_node(graph, second_map_entry)
        if second_map_exit is None:
            return False

        # The rewrite moves whole `IN_x`/`OUT_x` groups between the scope nodes, so a connector
        #  without an edge (or a data edge without a connector) breaks it half way through.
        if not all(
            mfhelper.scope_connectors_are_sound(graph, scope_node)
            for scope_node in (first_map_entry, first_map_exit, second_map_entry, second_map_exit)
        ):
            return False

        # To ensures that the `{src,dst}_subset` are properly set, run initialization. It is here to postpone it as
        #  much as possible, but now we have to look at the Memlets.
        probe = mfhelper.FusionProbe() if self.probe is None else self.probe
        for map_entry, map_exit in [(first_map_entry, first_map_exit), (second_map_entry, second_map_exit)]:
            # A name whose descriptor is gone makes `try_initialize()` below, and every
            #  `desc()` further down, raise instead of refusing.
            if not probe.scope_data_is_known(graph, sdfg, map_entry, map_exit):
                return False
            probe.initialize_boundary(graph, sdfg, map_entry, map_exit)

        # Tests if there are read write dependencies that are caused by the bodies
        #  of the Maps, such as referring to the same data. Note that this tests are
        #  different from the ones performed by `has_read_write_dependency()`, which
        #  only checks the data dependencies that go through the scope nodes.
        if self.has_inner_read_write_dependency(
            first_map_entry=first_map_entry,
            second_map_entry=second_map_entry,
            state=graph,
            sdfg=sdfg,
            param_repl=param_repl,
            symbols=probe.symbols,
        ):
            return False

        # Tests for read write conflicts of the two maps, this is only checking
        #  the data that goes through the scope nodes. `has_inner_read_write_dependency()`
        #  if used to check if there are internal dependencies.
        # Both tests below compare subsets at the facts inside the first Map; one resolver derives them once.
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

        # The fused Map runs where the second one does: a read of the first one must not move past a write.
        if mfhelper.read_overtaken_by_write(graph, first_map_entry, first_map_exit, second_map_entry, probe):
            return False

        # Two maps can be serially fused if the node decomposition exists and
        #  at least one of the intermediate output sets is not empty. The state
        #  of the pure outputs is irrelevant for serial Map fusion.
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

        # NOTE: NestedSDFGs in the producer's body with an InOut connector that writes
        # an intermediate are handled by ``_split_inout_for_intermediate``
        # below in ``apply`` -- we split the connector inside the NestedSDFG
        # (rename the inner read-side accesses to a fresh array bound to a new
        # input connector) so the standard rename machinery can rewire the
        # output-only connector without producing the mismatched-InOut
        # validation error. v1 splits only when every inner read AN of the
        # InOut name has ``in_degree == 0`` (the clean one-RMW-tasklet shape)
        # and refuses otherwise.
        # One fused in place keeps its name, so it needs no split.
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
        """The InOut connectors of ``nsdfg`` whose output reaches a container of ``intermediate_names``. A connector is
        matched by the container at the end of its output's memlet path, not by its own name: the two may differ."""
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
        """``True`` iff every inner AccessNode of ``name`` is either a pure
        read source (``in_degree == 0`` and ``out_degree > 0``) or a pure
        write sink (``in_degree > 0`` and ``out_degree == 0``), and no read can
        run after a write. Mixed-mode accesses (read AN whose downstream is also
        written in the same state, e.g. ``a -> ... -> a`` chains within one state)
        would require more elaborate use-def analysis than v1 handles, so we
        refuse those.
        """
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

        # The split binds every read to the INCOMING value, which is wrong for a read the control flow reaches
        # after a write -- a later state, or the writing state itself on the next trip of a loop: an
        # accumulation ``s = 0; for j: s = s - a[j]`` would read the array as it was before the map.
        after = StateReachability().apply_pass(inner_sdfg, {})[inner_sdfg.cfg_id]
        return not any(read in after.get(write, ()) for write in writing_states for read in reading_states)

    @staticmethod
    def _split_inout_for_intermediate(
        graph: dace.SDFGState,
        sdfg: dace.SDFG,
        first_map_entry: nodes.MapEntry,
        intermediate_names: set[str],
    ) -> None:
        """For each NestedSDFG inside ``first_map_entry``'s scope with an InOut
        connector that writes a container of ``intermediate_names``, split the connector:

        1. Allocate a fresh inner array ``__map_fusion_split_<name>`` (same
           shape / dtype as the original ``name`` inside the NestedSDFG).
        2. Rename every inner read-side AccessNode of ``name`` (``in_degree ==
           0``) to the fresh name; rename the memlet ``data`` on its outgoing
           edges.
        3. Drop the InOut input connector ``name`` from the outer NestedSDFG
           node and add the fresh ``__map_fusion_split_<name>`` input
           connector with the same dtype.
        4. Redirect the outer input edge feeding the old ``name`` input
           connector to the new connector.

        After this rewrite the NestedSDFG's ``name`` connector is OUTPUT-ONLY
        and the standard MapFusion rename machinery can rename it to
        ``__map_fusion_<name>`` without producing an InOut-mismatch.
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
        # NOTE: The after this point it is not legal to access the matched nodes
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

        # The rewrite below offsets subsets all the way down the two memlet trees, see
        #  [issue 1708](https://github.com/spcl/dace/issues/1703); a probe only initializes the scope boundary.
        for map_entry in (first_map_entry, second_map_entry):
            for edge in mfhelper.scope_edges(graph, map_entry, mfhelper.scope_contents(graph, map_entry)):
                edge.data.try_initialize(sdfg, graph, edge)

        # We have to get the scope_dict before we start mutating the graph.
        scope_dict: dict = graph.scope_dict().copy()

        # Before we do anything we perform the renaming.
        mfhelper.rename_map_parameters(
            first_map=first_map_exit.map,
            second_map=second_map_entry.map,
            second_map_entry=second_map_entry,
            state=graph,
            preferred=preferred,
        )

        # Now compute the partition. Because we have already renamed the parameters
        #  of the second Map, there is no need to perform any renaming, thus we can
        #  pass an empty `dict`.
        # The renaming above left the first Map and the topology as `can_be_applied()` saw them.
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
                # A node the first Map alone ordered stays in the scope both Maps share (cloudsc's ``zqx_order``)
                if enclosing_entry is not None and graph.in_degree(edge.dst) == 0:
                    graph.add_nedge(enclosing_entry, edge.dst, dace.Memlet())
            for ordering in graph.edges_between(edge.dst, second_map_entry) if not edge.data.is_empty() else ():
                graph.remove_edge(ordering)
                ordered.add(edge.dst.data)

        # Also before the rewiring: the reads of the first Map the second Map's writes must stay behind
        anti_dependences = mfhelper.anti_dependences(graph, first_map_entry, second_map_exit)

        # Collected BEFORE the rewiring, which deletes the intermediates carrying these edges.
        ordering_sources = self.ordering_sources_of_intermediates(
            graph, first_map_exit, exclusive_outputs | shared_outputs
        )

        # If any intermediate's data name is shared with an InOut connector of a
        # NestedSDFG in the producer's body, split the connector so the standard
        # rename machinery below produces a valid InOut-free shape.
        # One fused in place keeps its name, so it needs no split.
        intermediate_names = {
            e.dst.data for e in (exclusive_outputs | shared_outputs) if isinstance(e.dst, nodes.AccessNode)
        } - in_place
        if intermediate_names:
            self._split_inout_for_intermediate(graph, sdfg, first_map_entry, intermediate_names)

        # Now perform the actual rewiring, we handle each partition separately.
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
        # UNCONDITIONAL, mirroring the second_map_entry call below: ``relocate_nodes`` is the only
        # code that moves the EMPTY Memlets off ``first_map_exit``, and those are IN-edges, which
        # ``pure_outputs`` (out-edges, per the assert above) says nothing about. Gating on it meant
        # that a first Map whose only output is the intermediate kept its ordering in-edges until
        # ``graph.remove_node(first_map_exit)`` below deleted them with the node -- an assert failure
        # with asserts on, and a silently dropped ordering constraint under -O.
        mfhelper.relocate_nodes(
            from_node=first_map_exit,
            to_node=second_map_exit,
            state=graph,
            sdfg=sdfg,
            scope_dict=scope_dict,
            never_consolidate_edges=self.never_consolidate_edges,
            consolidate_edges_only_if_not_extending=self.consolidate_edges_only_if_not_extending,
        )

        # Now move the input of the second Map, that has no connection to the first
        #  Map, to the first Map. This is needed because we will later delete the
        #  exit of the first Map (which we have essentially handled above). Now
        #  we must handle the input of the second Map (that has no connection to the
        #  first Map) to the input of the first Map.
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

        # This will ensure that regardless in which order a set of fusable Maps are
        #  processed the label of the final Map will always be the same.
        first_map_label = first_map_exit.map.label
        second_map_label = second_map_entry.map.label
        if second_map_label < first_map_label:
            first_map_exit.map.label = second_map_label

        # Now turn the second output node into the output node of the first Map.
        second_map_exit.map = first_map_entry.map

        mfhelper.keep_anti_dependences(graph, anti_dependences)
        self.join_in_place_outputs(graph, second_map_exit, in_place | ordered)
        # The fused body now accesses them through nodes of its own: the analysis no longer holds for them.
        self.forget_single_use(sdfg, in_place)

        # Put back the happens-before the rewrite took out of the graph, see
        #  `ordering_sources_of_intermediates`.
        already_ordered = OrderedSet(iedge.src for iedge in graph.in_edges(first_map_entry) if iedge.data.is_empty())
        for src in ordering_sources:
            if src not in already_ordered:
                graph.add_edge(src, None, first_map_entry, None, dace.Memlet())

        # If we have "consolidated" edges, i.e., reused existing edges, then the set
        #  of that might have expanded, thus we have to propagate them. However,
        #  in case we never consolidated, i.e., all edges were preserved, then we
        #  can skip that step.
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
        """Partition the output edges of `first_map_exit` for serial Map fusion.

        The output edges of the first Map are partitioned into three distinct sets,
        defined as follows:
        * Pure Output Set `P`:
            These edges exits the first Map and does not enter the second Map. These
            outputs will be simply be moved to the output of the second Map.
        * Exclusive Intermediate Set `E`:
            Edges in this set leaves the first MapExit, enters an access node, from
            where a Memlet then leads immediately to the second Map. The memory
            referenced by this access node is not used anywhere else, thus it can
            be removed.
        * Shared Intermediate Set `S`:
            These edges are very similar to the one in `E` except that they
            are used somewhere else, thus they can not be removed and have to be
            recreated as output of the second Map.

        If strict data flow mode is enabled the function is rather strict if an
        output can be added to either intermediate set and might fail to compute
        the partition, even if it would exist.

        :return: If such a decomposition exists the function will return the three sets
            mentioned above in the same order. In case the decomposition does not exist,
            i.e., the maps can not be fused the function returns `None`.

        :param state: The in which the two maps are located.
        :param sdfg: The full SDFG in which we operate.
        :param first_map_exit: The exit node of the first Map.
        :param second_map_entry: The entry node of the second Map.
        :param param_repl: Use this Map to rename the parameter of the second Map, such
            that they match the one of the first Map.
        :param probe: What the probes of the unchanged state share, if any.

        :note: The output of this function is affected by the value of `self.assume_always_shared`,
            `require_all_intermediates` and by `self.require_exclusive_intermediates`.
        """
        # The three outputs set.
        pure_outputs: set[graph.MultiConnectorEdge[dace.Memlet]] = OrderedSet()
        exclusive_outputs: set[graph.MultiConnectorEdge[dace.Memlet]] = OrderedSet()
        shared_outputs: set[graph.MultiConnectorEdge[dace.Memlet]] = OrderedSet()

        # Set of intermediate nodes that we have already processed.
        processed_inter_nodes: OrderedSet[nodes.Node] = OrderedSet()

        # The producer subsets, and the consumer subsets once renamed, are written in the first Map's parameters
        probe = mfhelper.FusionProbe() if probe is None else probe
        facts = probe.symbols.facts_at(state, first_map_exit)

        # Now scan all output edges of the first exit and classify them
        for out_edge in state.out_edges(first_map_exit):
            intermediate_node: nodes.Node = out_edge.dst

            # Several exit edges may target one intermediate node, one per piece of it the
            #  body writes. They are classified independently and `handle_intermediate_set()`
            #  processes them as a group, sizing one reduced intermediate from all the pieces.
            processed_inter_nodes.add(intermediate_node)

            # If the second Map is not reachable from the intermediate node, then
            #  the output is pure and we can end here.
            if not probe.reaches(state, intermediate_node, second_map_entry):
                if self.require_all_intermediates:  # We do not allow pure output nodes.
                    return None
                pure_outputs.add(out_edge)
                continue

            # A node that only orders the second Map after this write hands nothing on: every way from it to that Map
            #  is an empty Memlet into its entry, and its body holds no node of the container. Fused, one Map makes
            #  both accesses, which `has_read_write_dependency()` has judged, and `apply()` drops the edges.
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

            # Another writer that the first Map does not feed would race the pieces this Map
            #  writes, so only edges from `first_map_exit` itself may join here.
            for intermediate_node_iedge in state.in_edges(intermediate_node):
                if intermediate_node_iedge is out_edge or intermediate_node_iedge.src is first_map_exit:
                    continue
                if probe.reaches(state, first_map_exit, intermediate_node_iedge.src):
                    return None

            # The following tests are _after_ we have determined if we have a pure
            #  output node, because this allows us to handle more exotic pure node
            #  cases, as handling them is essentially rerouting an edge, whereas
            #  handling intermediate nodes is much more complicated.

            # Empty Memlets are only allowed if they are in `\mathbb{P}`, which
            #  is also the only place they really make sense (for a MapExit).
            #  Thus if we now found an empty Memlet we reject it.
            #  One that orders the first Map before the readers of a node the second Map reads says, for the second
            #  Map, what the fused body does anyway: the fused Map runs in place of both, and `apply()` drops the
            #  edge. The node's other readers stay behind the fused Map (`apply()` orders them after its exit),
            #  unless one leads back into the second Map: that order would be a cycle.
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

            # For us an intermediate node must always be an access node, because
            #  everything else we do not know how to handle. It is important that
            #  we do not test for non transient data here, because they can be
            #  handled has shared intermediates.
            if not isinstance(intermediate_node, nodes.AccessNode):
                return None
            intermediate_desc: dace.data.Data = intermediate_node.desc(sdfg)
            if self.is_view(intermediate_desc, sdfg):
                return None
            # Reducing the intermediate is only implemented for these two, see
            #  `compute_offset_subset()`; a Stream or a Structure would reach `apply()` and
            #  raise there. The View test above has to stay first, a View *is* an Array.
            if not isinstance(intermediate_desc, (data.Scalar, data.Array)):
                return None

            # A data edge without a connector has no `IN_`/`OUT_` pair to follow into the scope.
            if out_edge.src_conn is None or not out_edge.src_conn.startswith("OUT_"):
                return None

            # Several edges may converge at the `IN_` connector of the first MapExit, one per
            #  piece of the intermediate the body writes. They are handled together, sizing the
            #  reduced intermediate from the box they tile; `tiled_producer_subset()` refuses the
            #  shapes where that box is not a faithful stand-in for the pieces. The zero case is
            #  always refused: `handle_intermediate_set()` has nothing to size the new
            #  intermediate from.
            #  The group spans every exit edge that targets this intermediate, not just this one:
            #  the consumers below read the whole node, so checking them against one connector's
            #  producers would refuse a read that a sibling connector plainly writes.
            producer_edges: list[graph.MultiConnectorEdge[dace.Memlet]] = [
                pedge
                for oedge in state.out_edges(first_map_exit)
                if oedge.dst is intermediate_node and oedge.src_conn is not None and oedge.src_conn.startswith("OUT_")
                for pedge in state.in_edges_by_connector(first_map_exit, "IN_" + oedge.src_conn[4:])
            ]
            if not producer_edges:
                return None
            # Fused in place, the intermediate is not reduced: what follows guards the reduced copy only.
            reduced = intermediate_node.data not in in_place
            group_subset = self.tiled_producer_subset(producer_edges, facts)
            # In place, pieces that do not tile a box (cloudsc's ``zsolqa[4, 0, i]`` and ``zsolqa[0, 4, i]``) are
            #  written back one by one, see `handle_intermediate_set()`.
            if group_subset is None and reduced:
                return None

            # The shape `apply()` will actually build, sized from the whole group.
            if group_subset is not None:
                raw_inter_shape, reduced_inter_shape, squeezed_dims = self.compute_reduced_intermediate(
                    producer_subset=group_subset, inter_desc=intermediate_desc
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

            # NestedSDFG producers together with the edge that connects them to the
            #  first MapExit, needed for the shared-mode write-coverage check below.
            nsdfg_producer_leaves: list[tuple[nodes.NestedSDFG, graph.MultiConnectorEdge[dace.Memlet]]] = []

            # Now check the constraints we have on the producers.
            #   - The source of the producer can not be a view (we do not handle this)
            #   - The edge shall also not be a reduction edge.
            #   - Defined location to where they write.
            #   - No dynamic Melets.
            #  Furthermore, we will also extract the subsets, i.e., the location they
            #  modify inside the intermediate array.
            #  Since we do not allow for WCR, we do not check if the producer subsets intersects.
            producer_subsets: list[subsets.Subset] = []
            for producer_edge in producer_edges:
                if producer_edge.data.is_empty():
                    continue
                if isinstance(producer_edge.src, nodes.AccessNode) and self.is_view(producer_edge.src, sdfg):
                    return None
                # A reducing producer stays separate: fused, its reduction runs inside every consumer iteration (an
                #  8-column sum: 19x slower on GH200, no gain at 64 columns). MapWCRFusion and MapPartialReduceFusion
                #  take the reduction cases.
                # So does one folding onto its prior value, which a fresh intermediate never holds (a split-off seed
                #  would be dropped as dead).
                from dace.transformation.passes.analysis import analysis  # Avoid import loop

                if analysis.resolved_at_leaf(producer_edge):
                    return None
                # A conditional writer fused into a consumer under another guard wraps the consumer's statements in the
                #  writer's guard, one nested SDFG each: warpx's per-particle maps went from 37 to 1603 nested SDFGs,
                #  1.7x slower. Under the same guard the two bodies merge into one (`NormalizeMapBody`, `MergeGuards`).
                if writes_conditionally(state, producer_edge) and not self.guarded_alike(
                    state, producer_edge, second_map_entry
                ):
                    return None
                # `compute_reduced_intermediate()` sizes the new intermediate from this subset
                #  and `compute_offset_subset()` walks it dimension by dimension, so a subset
                #  that is not a `Range` has neither `size()` nor
                #  `min_element()` to offer and would raise instead of refusing.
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

                # If we reduce the intermediate node then we also change the underlying
                #  memory layout, i.e. the strides. This change is not captured by the
                #  data dependency checks. Thus we have to check them separately here.
                for final_producer_edge in state.memlet_tree(producer_edge).leaves():
                    # An ordering edge someone routed through a data connector describes no write.
                    if final_producer_edge.data.is_empty():
                        continue
                    # The leaves of a WRITE tree are oriented `producer -> MapExit`, so the
                    #  producing node is `.src`; `.dst` is always a scope node (which made this
                    #  guard dead code and let a rank mismatch assert inside `apply()` instead).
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

            # We now determine the consumers of the intermediate node. For this, we
            #  look at the edges that leave the node and enter the second Map.
            #  This means that we ignore the actual consumer, who are inside the
            #  second Map scope. Instead we are only looking at the subset that the
            #  second Map consumes. Note that we allow the second Map to be found
            #  multiple times.
            found_second_map = False
            for intermediate_consumer_edge in state.out_edges(intermediate_node):
                # If the second MapEntry is not immediately reachable from the intermediate
                #  node, then ensure that there is no path that goes to it. Needed to
                #  prevent cycles.
                if intermediate_consumer_edge.dst is not second_map_entry:
                    if probe.reaches(state, intermediate_consumer_edge.dst, second_map_entry):
                        return None
                    continue

                # Ordering edge: no connector, and the data edge beside it already sequences the Maps.
                if intermediate_consumer_edge.data.is_empty():
                    continue
                found_second_map = True

                # The output of the top Map can not define a dynamic Map range in the
                #  second Map, and a non-empty edge with no connector at all describes an
                #  access the rewrite has no `OUT_` counterpart to follow.
                if intermediate_consumer_edge.dst_conn is None or not intermediate_consumer_edge.dst_conn.startswith(
                    "IN_"
                ):
                    return None

                # Now we look at all edges that leave the second MapEntry, i.e., the
                #  edges that feed the data to the actual consumers and define what is
                #  read inside the Map scope.
                # NOTE1: The subset still uses the old iteration variables.
                # NOTE2: In case of consumer Memlet we explicitly allow dynamic Memlets.
                #   This is different compared to the producer Memlet, where we do not
                #   allow such Memlets. This guarantees that the data is always present,
                #   even if it might not be read.
                has_found_a_consumer = False
                for inner_consumer_edge in state.out_edges_by_connector(
                    second_map_entry, "OUT_" + intermediate_consumer_edge.dst_conn[3:]
                ):
                    # An empty Memlet on a data connector is a shape the rewrite can not express.
                    if inner_consumer_edge.data.is_empty():
                        return None
                    consumer_subset = inner_consumer_edge.data.src_subset
                    # As for the producer side: `apply()` feeds this very subset to
                    #  `compute_offset_subset()`, which indexes it per dimension.
                    if not isinstance(consumer_subset, subsets.Range):
                        return None

                    # The consumer still uses the original symbols of the second Map, so we must rename them.
                    if param_repl:
                        consumer_subset = copy.deepcopy(consumer_subset)
                        symbolic.safe_replace(mapping=param_repl, replace_callback=consumer_subset.replace)

                    # Now we are checking if a single iteration of the first (top) Map
                    #  can satisfy all data requirements of the second (bottom) Map.
                    #  For this we look if the producer covers the consumer. It is
                    #  important that a consumer must be covered by exactly one producer.
                    prospective_producers = [
                        producer_subset
                        for producer_subset in producer_subsets
                        if producer_subset.covers(consumer_subset, facts)
                    ]
                    # In place, the consumer reads the container itself: what no producer of this iteration covers
                    #  is right as long as no other iteration writes it (NestForge #27, a recurrence whose row 0
                    #  another map wrote). Another writer of this node would stay unordered with the fused read.
                    if len(prospective_producers) != 1 and not (
                        intermediate_node.data in in_place
                        and all(e.src is first_map_exit for e in state.in_edges(intermediate_node))
                        and self.other_iterations_miss(
                            first_map_exit.map, list(producer_subsets), [consumer_subset], facts
                        )
                    ):
                        return None

                    # As for the producer we have to check if the reduction of the memory
                    #  layout of the intermediate can be handled.
                    for final_consumer_edge in state.memlet_tree(inner_consumer_edge).leaves():
                        final_consumer = final_consumer_edge.dst
                        # As on the producer side: shrinking the intermediate under a View
                        # leaves it addressing more elements than the container holds.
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

                # A dead `IN_x` on the second MapEntry (its `OUT_x` lost its consumer to DCE)
                #  leaves nothing to reroute, which `handle_intermediate_set()` can not express.
                if not has_found_a_consumer:
                    return None
            # Only ordering edges reach the second Map, so `has_found_a_consumer` is never bound.
            if not found_second_map:
                return None

            # After we have ensured coverage, we have to decide if the intermediate
            #  node can be removed (`\mathbb{E}`) or has to be restored (`\mathbb{S}`).
            #  Note that "removed" here means that it is reconstructed by a new
            #  output of the second Map.
            if self.is_shared_data(data=intermediate_node, state=state, sdfg=sdfg):
                # We found a non exclusive intermediate, but we only exclusive ones were
                #  requested. Thus the decomposition does not exist.
                if self.require_exclusive_intermediates:
                    return None

                # The intermediate data is used somewhere else, either in this or another state.
                # NOTE: If the intermediate is shared, then we will turn it into a
                #   sink node attached to the combined MapExit. Technically this
                #   should be enough, even if the same data appears again in the
                #   dataflow down streams. However, some DaCe transformations,
                #   I am looking at you `auto_optimizer()` do not like that. Thus
                #   if the intermediate is used further down in the same datadflow,
                #   then we consider that the maps can not be fused. But we only
                #   do this in the strict data flow mode.
                # `relaxed_dataflow` admits an access the node still reaches past the second Map: the fused Map writes
                #  the node before it as the first Map did. One reached only through the second Map would stand
                #  beside the rebuilt node, unordered with it (fuzz seed 1093 read such a privatized copy stale).
                if self.strict_dataflow and reduced:
                    if self._is_data_accessed_downstream(
                        data=intermediate_node.data,
                        graph=state,
                        begin=intermediate_node,  # is ignored itself.
                        avoid=second_map_entry if self.relaxed_dataflow else None,
                    ):
                        return None

                # In shared mode the pre-exit Memlet is reused verbatim to rebuild the
                #  intermediate behind the second Map, which only works while it names the
                #  intermediate. A "reversed" Memlet -- `data` names the inner buffer and
                #  `other_subset` the intermediate -- would assert inside `apply()`.
                #  TODO(phimuell): Lift this restriction, the exclusive branch handles it.
                if producer_edges[0].data.data != intermediate_node.data:
                    return None

                # In shared mode the intermediate is privatized into a per-iteration buffer
                #  that the fused Map writes back to the shared data. If a NestedSDFG producer
                #  claims (through its connector Memlet) to write the whole intermediate but
                #  actually only writes part of it -- e.g. a single element behind a
                #  data-dependent index, for which a frontend conservatively widened the
                #  Memlet -- the unwritten part of the privatized buffer is undefined and
                #  would be copied back over the shared data (and read by the consumer).
                #  The claim-based coverage test above cannot see this, because it compares
                #  the widened connector Memlets, which trivially cover each other. Refuse
                #  the fusion in that case (CloudSC `llindex1`/`iorder` selection sort). Fused in
                #  place, nothing is privatized and an unwritten element keeps its value.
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

        # Counted per NODE, not per edge: a node reached by several exit edges is one entry here
        #  and one group in `handle_intermediate_set()`.
        assert processed_inter_nodes == OrderedSet(e.dst for e in (pure_outputs | exclusive_outputs | shared_outputs))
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
        """Retarget one producer's MemletTree onto the reduced intermediate.

        The edge created at the MapExit only covers the last collection step; the tree below it
        still names the old intermediate and still addresses it at its original offset.

        :param state: The state being rewritten.
        :param new_pre_exit_edge: The freshly created edge into the reduced intermediate.
        :param inter_name: Name of the original intermediate.
        :param inter_desc: Descriptor of the original intermediate.
        :param new_inter_name: Name of the reduced intermediate.
        :param new_inter_desc: Descriptor of the reduced intermediate.
        :param producer_offset: Where the writes originally began.
        :param squeezed_dims: Dimensions dropped when the intermediate was reduced.
        :param is_scalar: Whether the reduced intermediate is a Scalar.
        """
        for producer_tree in state.memlet_tree(new_pre_exit_edge).traverse_children(include_self=False):
            producer_edge = producer_tree.edge

            # Ignore empty edges
            if producer_edge.data.is_empty():
                continue

            # In order to preserve the intrinsic direction of Memlets we only have to change
            #  the `.data` attribute of the producer Memlet if it refers to the old intermediate.
            #  If it refers to something different we keep it. Note that this case can only
            #  occur if the producer is an AccessNode.
            if producer_edge.data.data == inter_name:
                producer_edge.data.data = new_inter_name

            # Regardless of the intrinsic direction of the Memlet, the subset we care about
            #  is always `dst_subset`.
            if is_scalar:
                producer_edge.data.dst_subset = "0"
            elif producer_edge.data.dst_subset is not None:
                # Since we now write into a smaller memory patch, we must
                #  compensate for that. We do this by substracting where the write
                #  originally had begun.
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
        """This function handles the intermediate sets.

        The function is able to handle both the shared and exclusive intermediate
        output set, see `partition_first_outputs()`. The main difference is that
        in exclusive mode the intermediate nodes will be fully removed from
        the SDFG. While in shared mode the intermediate node will be preserved.
        The function assumes that the parameter renaming was already done.

        :param intermediate_outputs: The set of outputs, that should be processed.
        :param state: The state in which the Map is processed.
        :param sdfg: The SDFG that should be optimized.
        :param first_map_exit: The exit of the first/top Map.
        :param second_map_entry: The entry of the second Map.
        :param second_map_exit: The exit of the second Map.
        :param is_exclusive_set: If `True` `intermediate_outputs` is the exclusive set.
        :param facts: The facts that hold inside the first Map.
        :param in_place: The intermediates fused in place: the fused body accesses the original container, which
            survives as in shared mode.

        :note: Before the transformation the `state` does not have to be valid and
            after this function has run the state is (most likely) invalid.
        """

        map_params = first_map_exit.map.params.copy()

        # Grouped by intermediate NODE: several exit edges can write one node, and they share a
        #  single reduced intermediate, so processing them one edge at a time would mint one
        #  temporary per piece and leave the consumers reading whichever piece came last.
        grouped: dict[nodes.AccessNode, list[graph.MultiConnectorEdge[dace.Memlet]]] = {}
        for out_edge in intermediate_outputs:
            grouped.setdefault(out_edge.dst, []).append(out_edge)

        # Now we will iterate over all intermediate nodes and process them.
        #  If not stated otherwise the comments assume that we run in exclusive mode.
        for inter_node, out_edges in grouped.items():
            # In shared mode we want to recreate the intermediate node after the second Map.
            #  The first edge stands for the group wherever one representative is enough.
            out_edge = out_edges[0]
            inter_name = inter_node.data
            inter_desc = inter_node.desc(sdfg)

            # Now we will determine the shape of the new intermediate. This size of
            #  this temporary is given by the Memlets that go into the first MapExit.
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
                # A body that fused this container in place before holds it in a node already, no copy onto itself.
                #  Beside other pieces that node is not where they end: one computed from it (lulesh's ``a[i, 4]``
                #  from ``a[i, 2]``) would write back into what it reads.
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

                # This is the name of the new "intermediate" node that we will create.
                #  It will only have the shape `new_inter_shape` which is basically its
                #  output within one Map iteration.
                # NOTE: For exclusive intermediate data there is no name collision, but
                #   for shared intermediate there _might_ be a name collision if the
                #   intermediate could be used in another MapFusionVertical operation.
                new_inter_name: str = f"__map_fusion_{inter_name}"

                # Now generate the intermediate data container.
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

                # Get the subset that defined into which part of the old intermediate
                #  the old output edge wrote to. We need that to adjust the producer
                #  Memlets, since they now write into the new (smaller) intermediate.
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
                # Memlets have a lot of additional informations, to ensure that we get
                #  all of them, we have to do it this way. The main reason for this is
                #  to handle the case were the "Memlet reverse direction", i.e., `data`
                #  refers to the other end of the connection than before.
                assert pre_exit_edge.data.dst_subset is not None
                new_pre_exit_memlet_src_subset = copy.deepcopy(pre_exit_edge.data.src_subset)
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

            # Now after we have handled the input of the new intermediate node,
            #  we must handle its output. For this we have to "inject" the newly
            #  created intermediate into the second Map. We do this by finding
            #  the input connectors on the MapEntry, such that we know where we
            #  have to reroute inside the Map.
            # NOTE: Assumes that Map (if connected is the direct neighbour).
            conn_names: OrderedSet[str] = OrderedSet()
            for inter_node_out_edge in list(state.out_edges(inter_node)):
                if inter_node_out_edge.dst == second_map_entry:
                    # Redundant beside the data edge, and fusing would turn it into a self loop.
                    if inter_node_out_edge.data.is_empty():
                        state.remove_edge(inter_node_out_edge)
                        continue
                    assert inter_node_out_edge.dst_conn.startswith("IN_")
                    conn_names.add(inter_node_out_edge.dst_conn)
                else:
                    # If we found another target than the second MapEntry from the
                    #  intermediate node it means that the node _must_ survive,
                    #  i.e., we are not in exclusive mode.
                    assert not is_exclusive_set

            # Now we will reroute the connections inside the second Map, i.e.,
            #  instead of consuming the old intermediate node, they will now
            #  consume the new intermediate node.
            for in_conn_name in conn_names:
                out_conn_name = "OUT_" + in_conn_name[3:]

                for inner_edge in state.out_edges_by_connector(second_map_entry, out_conn_name):
                    if is_in_place:
                        state.remove_edge(inner_edge)
                        state.add_edge(
                            new_inter_node, None, inner_edge.dst, inner_edge.dst_conn, copy.deepcopy(inner_edge.data)
                        )
                        continue
                    # As for the producer side, we now read from a smaller array,
                    #  So we must offset them, we use the original edge for this.
                    assert inner_edge.data.src_subset is not None
                    consumer_offset = self.compute_offset_subset(
                        original_subset=inner_edge.data.src_subset,
                        intermediate_desc=inter_desc,
                        map_params=map_params,
                        producer_offset=producer_offset,
                    )

                    # Now create the memlet for the new consumer. To make sure that we get all attributes
                    #  of the Memlet we make a deep copy of it. There is a tricky part here, we have to
                    #  access `src_subset` however, this is only correctly set once it is put inside the
                    #  SDFG. Furthermore, we have to make sure that the Memlet does not change its direction.
                    #  i.e., that the association of `subset` and `other_subset` does not change. For this
                    #  reason we only modify `.data` attribute of the Memlet if its name refers to the old
                    #  intermediate. Furthermore, to play it safe, we only access the subset, `src_subset`
                    #  after we have inserted it to the SDFG.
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
                        # TODO(phimuell): Figuring out if `src_subset` is None is an error.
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

                        # We only modify the data if the Memlet refers to the old intermediate data.
                        #  We can not do this unconditionally, because it might change the intrinsic
                        #  direction of a Memlet and then `src_subset` would at the next `try_initialize`
                        #  be wrong. Note that this case only occurs if the destination is an AccessNode.
                        if consumer_edge.data.data == inter_name:
                            consumer_edge.data.data = new_inter_name

                        # Now we have to adapt the subsets.
                        if is_scalar:
                            consumer_edge.data.src_subset = "0"
                        elif consumer_edge.data.src_subset is not None:
                            # TODO(phimuell): Figuring out if `src_subset` is None is an error.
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

                # The edge that leaves the second MapEntry was already deleted. We now delete
                #  the edges that connected the intermediate node with the second MapEntry.
                for edge in list(state.in_edges_by_connector(second_map_entry, in_conn_name)):
                    assert edge.src == inter_node
                    state.remove_edge(edge)
                second_map_entry.remove_in_connector(in_conn_name)
                second_map_entry.remove_out_connector(out_conn_name)

            if is_exclusive_set and not is_in_place:
                # In exclusive mode the old intermediate node is no longer needed.
                #  This will also remove `out_edge` from the SDFG.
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
                # TODO(phimuell): Lift this restriction
                assert all(e.data.data == inter_name for e in pre_exit_edges)

                # This is the shared mode, so we have to recreate the intermediate
                #  node, but this time it is at the exit of the second Map.
                for pre_exit_edge in pre_exit_edges:
                    state.remove_edge(pre_exit_edge)
                    first_map_exit.remove_in_connector(pre_exit_edge.dst_conn)

                # This is the Memlet that goes from the Map internal intermediate
                #  temporary node to the Map output. This will essentially restore
                #  or preserve the output for the intermediate node. It is important
                #  that we use the data that `preExitEdge` was used. With several producers
                #  the restored write covers the box they tile, not any single piece of it.
                #  In place, pieces that tile no box are restored one by one.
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
        """Compute the size of the new (reduced) intermediate.

        `MapFusionVertical` does not only fuses Map, but, depending on the situation, also
        eliminates intermediate arrays between the two maps. To transmit data between
        the two maps a new, but much smaller intermediate is needed.

        :return: The function returns a tuple with three values with the following meaning:
            * The raw shape of the reduced intermediate.
            * The cleared shape of the reduced intermediate, essentially the raw shape
                with all shape 1 dimensions removed.
            * Indexes of the squeezed dimensions, i.e., the dimensions that were removed
                from the raw shape to get the cleared shape.

        :param producer_subset: The subset that was used to write into the intermediate.
        :param inter_desc: The data descriptor for the intermediate.
        """
        assert producer_subset is not None

        # Over approximation will leave us with some unneeded size one dimensions.
        #  If they are removed some dace transformations (especially auto optimization)
        #  will have problems.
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
        """Computes the memlet to correct read and writes of the intermediate.

        This is the value that must be substracted from the memlets to adjust, i.e
        (`memlet_to_adjust(correction, negative=True)`). If `producer_offset` is
        `None` then the function computes the correction that should be applied to
        the producer memlets, i.e., the memlets of the tree converging at
        `intermediate_node`. If `producer_offset` is given, it should be the output
        of the previous call to this function, with `producer_offset=None`. In this
        case the function computes the correction for the consumer side, i.e., the
        memlet tree that originates at `intermediate_desc`.

        :param original_subset: The original subset that was used to write into the
            intermediate, must be renamed to the final Map parameter.
        :param intermediate_desc: The original intermediate data descriptor.
        :param map_params: The parameter of the final Map.
        :param producer_offset: The correction that was applied to the producer side.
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
            # Here we are correcting some parts that over approximate (which partially
            #  does under approximate) might screw up. Consider two maps, the first
            #  Map only writes the subset `[:, 2:6]`, thus the new intermediate will
            #  have shape `(1, 4)`. Now also imagine that the second Map only reads
            #  the elements `[:, 3]`. From this we see that we can only correct the
            #  consumer side if we also take the producer side into consideration!
            #  See also the `transformations/mapfusion_test.py::test_offset_correction_*`
            #  tests for more.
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
        """This function tests if there are dependency inside the Maps.

        The function will scan and anaysize the body of the two Maps and look for
        inconsistencies. To detect them the function will scan the body of the maps
        and examine the all AccessNodes and apply the following rules:
        * If an AccessNode refers to a View, it is ignored. Because the source is
            either on the outside, in which case `has_read_write_dependency()`
            takes care of it, or the data source is inside the Map body itself.
        * An inconsistency is detected, if in each bodies there exists an AccessNode
            that refer to the same data.
        * An inconsistency is detected, if there exists an AccessNode that refers
            to non transient data. This is an implementation detail and could be
            lifted.

        Note that some of the restrictions of this function could be relaxed by
        performing more analysis.

        :return: The function returns `True` if an inconsistency has been found.

        :param first_map_entry: The entry node of the first Map.
        :param second_map_entry: The entry node of the second Map.
        :param state: The state on which we operate.
        :param sdfg: The SDFG on which we operate.
        :param param_repl: The renaming of the second Map's parameters; given, data both bodies access is no
            inconsistency where the accesses are apart in every iteration (:meth:`apart_in_every_iteration`).
        :param symbols: What resolves the facts inside the first Map.
        """
        first_map_body = mfhelper.scope_contents(state, first_map_entry)
        second_map_body = mfhelper.scope_contents(state, second_map_entry)

        # Find the data that is internally referenced. Because of the first rule above,
        #  we filter all views above.
        first_map_body_data, second_map_body_data = [
            {dnode.data for dnode in map_body if isinstance(dnode, nodes.AccessNode) and not self.is_view(dnode, sdfg)}
            for map_body in [first_map_body, second_map_body]
        ]

        facts = (SymbolResolver() if symbols is None else symbols).facts_at(state, state.exit_node(first_map_entry))
        # Global data a body touches only where its own Map's boundary does (the node an in-place fusion leaves between
        #  two updates of ``out[i]``) is seen by `has_read_write_dependency()`, so neither rule below applies to it.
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

        # If there is data that is referenced in both, then we consider this as an error
        #  this is the second rule above.
        # Unless both bodies touch their own slice of it each iteration: lulesh's per-element rows ``b[e, :, 0]`` and
        #  ``b[e, :, 2]``, updated in place by two element maps.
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

        # We consider it as a problem if any Map refers to non-transient data.
        #  This is an implementation detail and could be dropped if we do further
        #  analysis.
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
        """The subsets of ``name`` the access nodes in ``body`` are read at, then written at, parameters renamed by
        ``param_repl``; ``None`` for a side with an access no subset describes."""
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
        """Test if there is a read write dependency between the two maps to be fused.

        The function checks three different things.
        * The function will make sure that there is no read write dependency between
            the input and output of the fused maps. For that it will inspect the
            respective subsets of the inputs of the MapEntry of the first and the
            outputs of the MapExit node of the second Map.
        * The second part partially checks the intermediate nodes, it mostly ensures
            that there are not views and that they are not used as output of the
            combined Map. Note that it is allowed that an intermediate node is also
            an input to the first Map.
        * In case an intermediate node, is also used as input node of the first Map,
            it is forbidden that the data is used as output of the second Map, the
            function will do additional checks. This is needed as the partition function
            only checks the data consumption of the second Map can be satisfied by the
            data production of the first Map, it ignores any potential reads made by
            the first Map's MapEntry.

        :return: `True` if there is a conflict between the maps that can not be handled.
            If there is no conflict or if the conflict can be handled `False` is returned.

        :param first_map_entry: The entry node of the first Map.
        :param second_map_entry: The entry node of the second Map.
        :param param_repl: Dict that describes how to rename the parameters of the second Map.
        :param state: The state on which we operate.
        :param sdfg: The SDFG on which we operate.
        :param symbols: The resolver of a probe asking several questions of the unchanged state, if any.
        """
        first_map_exit: nodes.MapExit | None = mfhelper.safe_exit_node(state, first_map_entry)
        second_map_exit: nodes.MapExit | None = mfhelper.safe_exit_node(state, second_map_entry)
        if first_map_exit is None or second_map_exit is None:
            return True
        # Every subset compared is written in the first Map's parameters
        facts = (SymbolResolver() if symbols is None else symbols).facts_at(state, first_map_exit)

        # Get the read and write sets of the different maps, note that Views
        #  are not resolved yet.
        access_sets: list[dict[str, nodes.AccessNode]] = []
        # The container each access resolves to, Views followed, and the ones a scope node reaches more than once.
        resolved_sets: list[set[str]] = []
        repeated: list[set[str]] = []
        for scope_node in [first_map_entry, first_map_exit, second_map_entry, second_map_exit]:
            access_set: set[nodes.AccessNode] = self.get_access_set(scope_node, state)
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
        # One container through two access nodes, or two Views, of one scope node is a dependency this function
        #  does not analyse. Every test below is about data a Map writes: read twice and written by neither Map,
        #  the container is an input like any other; written twice and read by neither, only its writes are compared,
        #  edge by edge (bout_elm_pb's ``ddt_Psi`` planes).
        written_twice = repeated[1] | repeated[3]
        reads = resolved_sets[0] | resolved_sets[2]
        if written_twice & reads or (repeated[0] | repeated[2]) & (resolved_sets[1] | resolved_sets[3]):
            return True
        real_read_map_1, real_write_map_1, real_read_map_2, real_write_map_2 = resolved_sets

        # We do not allow that the first and second Map each write to the same data.
        #  This essentially ensures that an intermediate can not be used as output of
        #  the second Map at the same time. It is actually stronger as it does not
        #  take their role into account.
        # Relaxed for data neither Map reads and whose written regions are disjoint: every element of it then has
        # one writer, so the fused Map writes the same values in any order (bout_elm_pb's ``ddt_P``, one z plane
        # from the first Map and the others from the second).
        # Relaxed for data a Map reads as well if no iteration touches what another writes: each iteration then runs
        #  the first Map's accesses and the second's in order, in place (cloudsc's ``zsolqa[i, 1, 4]`` updated twice).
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
                # A copy from another buffer into the first exit writes at the exit, after every node of the fused body:
                #  only a read through the second entry, which the rewiring routes to the copied value, sees it first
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

        # These are the names (unresolved) and the access nodes of the data that is used
        #  to transmit information between the maps. The partition function ensures that
        #  these nodes are directly connected to the two maps.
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

        # If the number are different then a data is accessed through different
        #  AccessNodes. We could analyse this, but we will consider this as a data race.
        if len(exchange_names) != len(exchange_nodes):
            return True
        assert all(exchange_node.data in exchange_names for exchange_node in exchange_nodes)

        # For simplicity we assume that the nodes used for exchange are not views.
        if any(self.is_view(exchange_node, sdfg) for exchange_node in exchange_nodes):
            return True

        # This is the names of the node that are used as input of the first Map and
        #  as output of the second Map. We have to ensure that there is no data
        #  dependency between these nodes.
        # NOTE: This set is not required to be empty. It might look as this would
        #   create a data race, but it is save. The reason is because all data has
        #   to pass through the intermediate we create, this will separate the reads
        #   from the writes.
        fused_inout_data_names: set[str] = set(read_map_1.keys()).intersection(write_map_2.keys())

        # The names above are unresolved: a read through a View of what the second Map writes (or the reverse) is
        #  missed by them, and the View's subsets do not compare with the container's.
        if not (real_read_map_1 & real_write_map_2) <= fused_inout_data_names:
            return True

        # If a data container is used as input and output then it can not be a view (simplicity)
        if any(self.is_view(read_map_1[name], sdfg) for name in fused_inout_data_names):
            return True

        # A data container can not be used as output (of the second as well as the
        #  combined Map) and as intermediate. If we would allow that the Map would
        #  have two output nodes one the original one and the second is the created
        #  node that is created because the intermediate is shared. `relaxed_dataflow` handles it, in place.
        if not self.relaxed_dataflow and not fused_inout_data_names.isdisjoint(exchange_names):
            return True

        # While it is forbidden that a data container, used as intermediate, is also
        #  used as output of the second Map. It is allowed that the data container
        #  is used as intermediate and as input of the first Map. The partition only
        #  checks that the data dependencies are mean, i.e., what is read by the second
        #  Map is also computed (written to the intermediate) it does not take into
        #  account the first Map's read to the data container.
        #  To make an example: The partition function will make sure that if the
        #  second Map reads index `i` from the intermediate that the first Map writes
        #  to that index. But it will not care if the first Map reads (through its
        #  MapEntry) index `i + 1`. In order to be valid me must ensure that the first
        #  Map's reads and writes to the intermediate are pointwise.
        #  Note that we only have to make this check if it is also an intermediate node.
        #  Because if it is not read by the second Map it is not a problem as the node
        #  will end up as an pure output node anyway.
        read_write_map_1 = set(read_map_1.keys()).intersection(write_map_1.keys())
        datas_to_inspect = read_write_map_1.intersection(exchange_names)
        for data_to_inspect in datas_to_inspect:
            # Now get all subsets of the data container that the first Map reads
            #  from or writes to and check if they are pointwise.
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
            # An access that could not be described leaves point-wise-ness unproven.
            if read_subsets is None or write_subsets is None:
                return True
            all_subsets: list[subsets.Subset] = read_subsets + write_subsets
            if not self.test_if_subsets_are_point_wise(all_subsets, facts, first_map_entry.map.params):
                # A privatized copy would hide the first Map's own writes from its reads; the intermediate is then
                #  fused in place, which needs no other iteration of the first Map to write what either Map reads.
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

        # If there is no intersection between the input and output data, then we can
        #  we have nothing to check.
        if len(fused_inout_data_names) == 0:
            return False

        # Now we inspect if there is a read write dependency, between data that is
        #  used as input and output of the fused Map. There is no problem is they
        #  are pointwise, i.e., in each iteration the same locations are accessed.
        #  Essentially they all boil down to `a += 1`.
        for inout_data_name in fused_inout_data_names:
            # The subsets that define reading are given by the first MapEntry node
            read_subsets = self.find_subsets(
                node=read_map_1[inout_data_name],
                scope_node=first_map_entry,
                state=state,
                sdfg=sdfg,
                param_repl=None,
            )
            #  While the subsets defining writing are given by the second MapExit
            #  node, there we also have to apply renaming.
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
            # Now we can test if these subsets are point wise, or a read another iteration's write cannot reach:
            #  lulesh's ``a[i, 4]`` from ``a[i, 2]`` and ``a[i, 3]``
            if not self.test_if_subsets_are_point_wise(
                all_subsets, facts, first_map_entry.map.params
            ) and not self.other_iterations_miss(first_map_entry.map, write_subsets, read_subsets, facts):
                return True
            del all_subsets

        # No read write dependency was found.
        return False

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
                    swept = helpers.swept_range(write, param, lo, hi)
                    for other, other_begin, other_end in params:
                        if other != param:
                            swept = helpers.swept_range(swept, other, other_begin, other_end)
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
                accessed[0] + accessed[1], facts, first_map_entry.map.params
            ):
                in_place.add(name)
        for edge in state.out_edges(first_map_exit):
            if edge.src_conn is None or not isinstance(edge.dst, nodes.AccessNode) or edge.dst.data in in_place:
                continue
            producers = list(state.in_edges_by_connector(first_map_exit, "IN_" + edge.src_conn[4:]))
            # If this Map is the only writer and nothing else keeps the element alive, reading a skipped one is undefined
            if any(p.data.dynamic for p in producers) and (
                self.is_shared_data(edge.dst, state, sdfg)
                or edge.dst.desc(sdfg).lifetime != dtypes.AllocationLifetime.Scope
                or self._in_a_cycle(state)
            ):
                in_place.add(edge.dst.data)
        return in_place

    def test_if_subsets_are_point_wise(
        self, subsets_to_check: list[subsets.Subset], facts: symbolic.Facts, params: Collection[str]
    ) -> bool:
        """Point wise means that they are all the same.

        If a series of subsets are point wise it means that all Memlets, access
        the same data. This is an important property because the whole Map fusion
        is build upon this.
        If the subsets originates from different maps, then they must have been
        renamed.

        Equal subsets name one element per iteration only if they follow the iteration. A subset that
        mentions no parameter of the Map and spans more than one element (the whole array, as a body that
        indexes through another array leaves it) is touched whole by every iteration: the iterations overlap,
        so it is not point wise however equal the subsets are.

        :param subsets_to_check: The list of subsets that should be checked.
        :param facts: The facts that hold where the subsets are accessed.
        :param params: The parameters of the first Map, the ones the subsets are written in.
        """
        # Fewer than two subsets means we never saw both sides of the access -- e.g. the node only
        #  reaches the scope through ORDERING edges, so `find_subsets()` found nothing to compare.
        #  Point-wise-ness is then unproven, and the caller must treat that as a dependency.
        if len(subsets_to_check) < 2:
            return False

        # We will check everything against the master subset.
        master_subset = subsets_to_check[0]
        for ssidx in range(1, len(subsets_to_check)):
            subset = subsets_to_check[ssidx]
            # The original code used `Range.offset` here, but that one had trouble
            #  for `r1 = 'j, 0:10'` and `r2 = 'j, 0`. The solution would be to test
            #  symmetrically, i.e., `r1 - r2` and `r2 - r1`. However, if we would
            #  have `r2_1 = 'j, 0:10'` it consider it as failing, which is not
            #  what we want. Thus we will use symmetric cover.
            if not master_subset.covers(subset, facts):
                return False
            if not subset.covers(master_subset, facts):
                return False

        # Equal to each other, but only a subset that follows the iteration names a different element in each.
        if isinstance(master_subset, subsets.Range):
            single_element = all(begin == end for begin, end, step in master_subset.ranges)
            if not single_element and {str(symbol) for symbol in master_subset.free_symbols}.isdisjoint(params):
                return False

        # All subsets are equal to the master subset, thus they are equal to each other.
        #  This means that the data accesses, described by this transformation is
        #  point wise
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
        """Tests if `data` is shared data, i.e., it can not be removed from the SDFG.

        The function returns `True` is `data` refers to shared data and `False` otherwise.
        The process to determine this is as follows:
        1) If `assume_always_shared` is `True` the function will return `True` immediately.
        2) If the AccessNode `data` has more than one outgoing edge or more than one incoming edge
            it is classified as shared.
        3) If `data` refers to non transient memory it is classified as shared.
        4) If `FindSingleUseData` is in the pipeline it will be used. I.e., it will check if `data`
            is in the set and return `True` or `False` otherwise.
        5) The function will perform a scan of the SDFG.

        :param data: The transient that should be checked.
        :param state: The state in which the fusion is performed.
        :param sdfg: The SDFG in which we want to perform the fusing.
        """

        # Do not perform a scan just pretend that it is shared.
        if self.assume_always_shared:
            return True

        # Non transient data must be reconstructed anyways, so it is by definition shared.
        if not data.desc(sdfg).transient:
            return True

        # If the data is used (read/write) by more than one entity then it is shared (in this
        #  state) and we do not have to scan the whole SDFG.
        # NOTE: We cannot use `state.{in, out}_degree(data) > 1` because we allow
        #   multiple connections between the intermediates and the Maps, thus we have to
        #   look at all adjacent nodes.
        # NOTE: We have to do these checks before we consult the pipeline results or perform a
        #   scan, because the `FindSingleUseData` pass and the scan, ignore the degree, and we
        #   need to check for "shared data" within the state separately.
        unique_sources = {iedge.src for iedge in state.in_edges(data)}
        if len(unique_sources) > 1:
            return True
        unique_destinations = {oedge.dst for oedge in state.out_edges(data)}
        if len(unique_destinations) > 1:
            return True

        # When this transformation runs inside a pipeline that declared `FindSingleUseData` as a
        #   dependency, the cached analysis arrives through `self._pipeline_results`, which
        #   `match_patterns` installs on every match before calling `can_be_applied` (issue#1911 --
        #   the member used to be set only during `apply()`, so a predicate could not see it).
        #   `_single_use_data` remains for callers that drive this transformation through
        #   `apply_to()` and have the analysis in hand; the pipeline results win when both are set.
        # Function-local import: `dace.transformation.passes` pulls in the dataflow transformations
        # this module belongs to, so importing the analysis at module level is an import cycle.
        from dace.transformation.passes.analysis import FindSingleUseData

        # The pass's own `__name__` is the pipeline-results key. Spelling it as a literal is what
        # let it drift to "FindSingelUseData", which matches nothing the pipeline ever stores -- so
        # this branch was dead and every lookup silently fell through to a full per-candidate scan.
        single_use_data_key = FindSingleUseData.__name__
        single_use_data = None
        if self._pipeline_results is not None and single_use_data_key in self._pipeline_results:
            single_use_data = self._pipeline_results[single_use_data_key]
        elif self._single_use_data is not None:
            single_use_data = self._single_use_data

        # If the single-use-data cache is present AND covers this SDFG, use it. A
        # cached ``Dict[SDFG]`` can legitimately miss an SDFG created after the cache
        # was built -- canonicalization's residual ``LoopToMap`` mints
        # ``SDFG('loop_body')`` NestedSDFGs downstream of the ``FindSingleUseData``
        # analysis -- so a missing key means "not yet analyzed", not an invariant
        # violation. Fall back to a fresh scan rather than asserting (a stale-cache
        # ``KeyError`` was the durbin/channel_flow canonicalization flake) -- the scan
        # is the same computation the no-cache path performs.
        if single_use_data is not None and sdfg in single_use_data:
            return data.data not in single_use_data[sdfg]

        # No cache, or a cache that predates this SDFG: scan.
        return self._scan_sdfg_if_data_is_shared(data=data, state=state, sdfg=sdfg)

    def _scan_sdfg_if_data_is_shared(
        self,
        data: nodes.AccessNode,
        state: dace.SDFGState,
        sdfg: dace.SDFG,
    ) -> bool:
        """Scans `sdfg` to determine if `data` is shared.

        Note that it is not safe to use this function directly, instead the `is_shared_data()`
        should be used. The function will scan the entire SDFG and looks if it found another
        AccessNode that refers to the same data as `data`.

        :param data: The AccessNode that should checked if it is shared.
        :param sdfg: The SDFG for which the set of shared data should be computed.
        """

        # These checks ensure that this function is not called directly.
        assert data.desc(sdfg).transient
        assert len({iedge.src for iedge in state.in_edges(data)}) <= 1
        assert len({oedge.dst for oedge in state.out_edges(data)}) <= 1

        # Scan all states to see if another AccessNode is found that refers to the same data.
        data_name: str = data.data
        for state in sdfg.states():
            for dnode in state.data_nodes():
                if dnode.data == data_name:
                    # We found an AccessNode referring to the data to check. This indicates
                    #  only shared if the node is not `data`.
                    if dnode is not data:
                        return True

        # Test if the data is referenced in the interstate edges.
        for edge in sdfg.edges():
            if data_name in edge.data.free_symbols:
                # The data is used in the inter state edges. So it is shared.
                return True

        # Test if the data is referenced inside a control flow, such as a conditional
        #  block or loop condition.
        for cfr in sdfg.all_control_flow_regions():
            if data_name in cfr.used_symbols(all_symbols=True, with_contents=False):
                return True

        # The `data` is not used anywhere else, thus `data` is not shared.
        return False

    def _is_data_accessed_downstream(
        self,
        data: str,
        graph: dace.SDFGState,
        begin: nodes.Node,
        avoid: nodes.Node | None = None,
    ) -> bool:
        """Tests if there is an AccessNode for `data` downstream of `begin`.

        Essentially, this function starts a DFS at `begin` and checks every
        AccessNode that is reachable from it. If it finds such a node it will
        check if it refers to `data` and if so, it will return `True`.
        If no such node is found it will return `False`.
        Note that the node `begin` will be ignored.

        :param data: The name of the data to look for.
        :param graph: The graph to explore.
        :param begin: The node to start exploration; The node itself is ignored.
        :param avoid: If given, only an AccessNode that every path from `begin` reaches through `avoid` counts.
        """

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
        return any(id(node) not in around for node in reached(None, first_only=False))

    def get_access_set(
        self,
        scope_node: nodes.MapEntry | nodes.MapExit,
        state: SDFGState,
    ) -> set[nodes.AccessNode]:
        """Computes the access set of a "scope node".

        If `scope_node` is a `MapEntry` it will operate on the set of incoming edges
        and if it is an `MapExit` on the set of outgoing edges. The function will
        then determine all access nodes that have a connection through these edges
        to the scope nodes, edges that does not lead to access nodes or are empty are ignored.
        The function returns a set that contains all access nodes that were found.
        It is important that this set will also contain views.

        :param scope_node: The scope node that should be evaluated.
        :param state: The state in which we operate.
        """
        if isinstance(scope_node, nodes.MapEntry):
            get_edges = lambda node: state.in_edges(node)  # noqa: E731 [lambda-assignment]
            other_node = lambda e: e.src  # noqa: E731 [lambda-assignment]
        else:
            get_edges = lambda node: state.out_edges(node)  # noqa: E731 [lambda-assignment]
            other_node = lambda e: e.dst  # noqa: E731 [lambda-assignment]
        # Ordering edges excluded: an empty Memlet transfers no data, so the node it connects is not
        # ACCESSED through the scope node at all. Counting one as an access reports a node with no
        # subset to describe it, which then reads as an unanalyzable access and refuses the fusion.
        access_set: set[nodes.AccessNode] = {
            node
            for node, edge in ((other_node(e), e) for e in get_edges(scope_node))
            if isinstance(node, nodes.AccessNode) and not edge.data.is_empty()
        }

        return access_set

    def find_subsets(
        self,
        node: nodes.AccessNode,
        scope_node: nodes.MapExit | nodes.MapEntry,
        state: dace.SDFGState,
        sdfg: SDFG,
        param_repl: dict[str, str] | None,
    ) -> list[subsets.Subset] | None:
        """Finds all subsets that access `node` within `scope_node`.

        The function will not start a search for all consumer/producers.
        Instead it will locate the edges which is immediately inside the
        Map scope.

        :return: The subsets, which is empty if `node` only reaches `scope_node` through edges that
            are not bound to a scope connector (ORDERING edges, dynamic Map ranges). `None` if an
            access could not be described at all, which the caller has to treat as a dependency.

        :param node: The access node that should be examined.
        :param scope_node: We are only interested in data that flows through this node.
        :param state: The state in which we operate.
        :param sdfg: The SDFG object.
        :param param_repl: `dict` that describes the parameter renaming that should be
            performed. Can be `None` to skip the processing.
        """
        # Is the node used for reading or for writing.
        #  This influences how we have to proceed.
        # Only edges bound to a scope connector describe a data access, and only those have an
        #  `IN_`/`OUT_` counterpart to follow into the scope. An empty Memlet is a pure ORDERING
        #  edge and carries no connector at all, and a dynamic Map range binds a symbol instead of
        #  data; neither accesses `node` through `scope_node`, so neither contributes a subset.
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
        """Find the original data of a View.

        Given the View `view`, the function will trace the view back to the original
        access node. For convenience, if `view` is not a `View` the argument will be
        returned.

        :return: The AccessNode the View ultimately refers to, or `None` if the view chain is
            broken, i.e. nothing in this state defines the View.

        :param view: The view that should be traced.
        :param state: The state in which we operate.
        :param sdfg: The SDFG on which we operate.
        """

        # Test if it is a view at all, if not return the passed node as source.
        if not self.is_view(view, sdfg):
            return view

        # This is the node that defines the view.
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
        """Check if the nested SDFG can be handled.

        If the intermediate is consumed by the nested SDFG, then it might be needed,
        to modify the strides of the inner data. This function is called to check
        if `_modify_mapped_data_descriptor_in_nested_sdfg()` can handle this.

        :param state: The state in which we operate.
        :param sdfg: The SDFG on which we operate.
        :param nsdfg: The nested SDFG object that we should examine.
        :param intermediate: The intermediate node.
        :param reduced_intermediate_shape: Shape of the intermediate when it is reduced.
        :param outer_edge: The (final) edge that connects the intermediate with the nested SDFG.
        """
        is_incomming_edge = outer_edge.dst is nsdfg
        assert (is_incomming_edge) or (outer_edge.src is nsdfg)

        inner_sdfg = nsdfg.sdfg
        inner_data = outer_edge.dst_conn if is_incomming_edge else outer_edge.src_conn
        # A connector with no matching inner array is a shape we can not reason about.
        if inner_sdfg is None or inner_data not in inner_sdfg.arrays:
            return False
        inner_desc = inner_sdfg.arrays[inner_data]

        # Connectors carry the inner name. On the write side `apply()` splits the InOut connector before renaming
        #  (`_split_inout_for_intermediate`), so the read and the write end up on separate connectors; the read side
        #  has no such split and stays refused.
        if is_incomming_edge and inner_data in nsdfg.out_connectors:
            return False

        # The inner data is an array or a scalar.
        if not isinstance(inner_desc, (data.Array, data.Scalar)):
            return False

        # If the inner data is a scalar, then there is no issue with mapping of strides
        #  thus it is naturally handled. The same holds if the inner array has shape `(1,)`.
        if isinstance(inner_desc, data.Scalar):
            return True
        if len(inner_desc.shape) == 1 and inner_desc.shape[0] == 1:
            return True

        if inner_desc.is_equivalent(intermediate.desc(sdfg)):
            # The connector is the intermediate itself and is reduced with it (see ``dealias.reduce_connector``),
            # which also restates the views of it whose rank matches the reduced intermediate, with or without its
            # degenerate dimensions (depending on `strict_dataflow`). A view of a single element has no strides.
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

        # We do not allow nested handling, i.e. the data can not be passed to another
        #  nested SDFG. Otherwise it would become too complicated. Thus we now check
        #  if the data is passed further down, by inspecting all nested SDFG.
        # TODO(phimuell): Implement recursive handling.
        for inner_state in inner_sdfg.states():
            for inner_node in inner_state.nodes():
                if isinstance(inner_node, nodes.AccessNode) and inner_node.data == inner_data:
                    # Test if the data is only used in the way indicated by the outer usage.
                    if is_incomming_edge and inner_state.in_degree(inner_node) != 0:
                        return False
                    elif (not is_incomming_edge) and inner_state.out_degree(inner_node) != 0:
                        return False

                    # Test if the data is not used by views, because we also would have to modify them.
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
                    # Test if the data is not passed further into nested SDFG.
                    # TODO(phimuell): Probably only one kind of edge needs to be tests, this is
                    #   implied by the AccessNode test above.
                    edges_to_inspect = itertools.chain(
                        inner_state.in_edges(inner_node), inner_state.out_edges(inner_node)
                    )
                    for inner_edge in edges_to_inspect:
                        if inner_edge.data.data == inner_data:
                            return False

        # In certain cases we actually allow an adjustment of the inner descriptor, this adjustment
        #  is done by `_updated_inner_strides_of_nested_sdfg()`.

        # A case that we allow is that that whole reduced intermediate is passed into the nested
        #  SDFG. This sounds simple to check but it is not.
        if len(inner_desc.shape) != len(reduced_intermediate_shape):
            pass
        elif len(nsdfg.symbol_mapping) == 0:
            # If there is no symbol mapping involved we require that the shapes of the inner and
            #  the outer descriptor matches exactly and that the inner shape does not have any
            #  symbols. This is to avoid issues with symbol aliasing.
            if not all(str(s).isdigit() for s in inner_desc.shape):
                return False
            if reduced_intermediate_shape == inner_desc.shape:
                return True
        else:
            # In case there is a symbol mapping, we can not simply compare, but must consider
            #  symbol remapping. Furthermore, all symbols in the shape must come from the mapping,
            #  this is also to avoid aliasing.  For simplicity we do the check by rewriting the
            #  shape of the inner data descriptor in terms of outer symbols. This is for simplicity only.
            free_symb_inner_shape = set()
            for s in inner_desc.shape:
                if isinstance(s, symbolic.sympy.Basic):
                    free_symb_inner_shape |= set(map(str, s.free_symbols))

            # Symbols not supplied by the outside are used.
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

        # There is no reason for us to allow it.
        return False

    @staticmethod
    def guarded_alike(
        state: SDFGState, producer_edge: graph.MultiConnectorEdge[dace.Memlet], second_map_entry: nodes.MapEntry
    ) -> bool:
        """Whether a conditional write is a guard body's unconditional write, and every reader of it in the second Map
        runs under a provably equal guard: then no element is read that the write skipped.

        Each side is a nested SDFG whose only non-empty block is one single-branch guard over one state, with no
        interstate assignment, whose condition reads symbols only and no Map parameter: nothing in the state can
        change it between the two.
        """
        from dace.transformation.interstate.move_if_into_map import single_meaningful_state
        from dace.transformation.interstate.move_map_invariant_if_up import (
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
                if consumer is None or not symbolic.guards_equal(producer[0], consumer[0]):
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
        """Whether a NestedSDFG producer updates the whole intermediate in place in every iteration of the first Map.

        Its connector is then in and out, and claims the whole intermediate: iteration ``i`` reads what iteration
        ``i - 1`` wrote, so the value the second Map reads at ``i`` is not final until the last iteration. Fusing
        would hand the consumer an intermediate state.
        """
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
        # A window of fixed extent that moves with an iteration of the first Map is a different part of the array in
        # two iterations, so it is never the whole array (and a single iteration was let through above)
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
        """Check if a NestedSDFG producer fully defines the intermediate it claims to write.

        The connector Memlet of a NestedSDFG producer is a *claim*; frontends widen it
        conservatively (e.g. to the whole array when the write index is data dependent).
        In shared mode the intermediate is privatized into a fresh per-iteration buffer
        that is written back to the shared data, so the claim must actually be fulfilled
        by the NestedSDFG's body -- otherwise undefined data is read back and copied over
        the shared intermediate.

        At least one inner write -- translated through the NestedSDFG's symbol mapping --
        must cover the claim, in the coordinates of the intermediate: a connector passes
        the whole array, so inner and outer coordinates coincide. A claim of one element
        is no exception: `if (c) t[k] = v` leaves that element undefined in the buffer.
        Subsets referencing anything but outer symbols, the Map parameters and the symbols
        of the claim (e.g. a data container used as index) make coverage undecidable and
        are refused.

        Only writes that happen on *every* execution of the nest count as evidence, see
        `_unconditionally_executed_states()`, and every subset comparison that cannot be
        decided counts against fusing, see `_subset_definitely_covers()`.

        :param nsdfg: The NestedSDFG that produces the intermediate.
        :param producer_leaf_edge: The edge connecting the NestedSDFG to the first
            MapExit (the leaf of the producer Memlet tree).
        :param intermediate_node: The intermediate AccessNode.
        :param first_map_exit: The exit of the first (producing) Map.
        :param sdfg: The SDFG in which the fusion is performed.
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
                        # A missing subset does NOT mean that the whole container is written.
                        #  For a copy the transferred shape comes from `Memlet.subset` and the
                        #  absent other side only means "based at index zero", see
                        #  `memlet_copy_to_absolute_strides()`; and on a Memlet that was never
                        #  initialized (`_is_data_src` is still `None`) `dst_subset` reports
                        #  `None` for a perfectly ordinary single element write. Neither proves
                        #  anything about coverage, so this edge is simply not evidence.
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
        """Strict version of `outer.covers(inner)` that is `True` only on positive proof.

        `Subset.covers()` does not raise on a dimensionality mismatch, it RETURNS a
        `ValueError` instance, and that instance is truthy -- so `if a.covers(b)` silently
        reads a rank mismatch as "covered". `SubsetUnion.covers()` folds such instances
        through `any()`, turning them into a real `True`. This wrapper reports covering only
        for two plain `Range`s of equal rank whose `covers()`
        returned the literal `True`; everything else, undecidable or merely unusual, is
        reported as "does not cover".

        :param outer: The subset that should cover.
        :param inner: The subset that should be covered.
        :param facts: The facts that hold where both subsets are compared.
        """
        if not (isinstance(outer, subsets.Range) and isinstance(inner, subsets.Range)):
            return False
        if outer.dims() != inner.dims():
            return False
        return outer.covers(inner, facts)

    @staticmethod
    def _unconditionally_executed_states(inner_sdfg: SDFG) -> list[SDFGState]:
        """The states of `inner_sdfg` that every execution of it passes through.

        A write only proves that a container is defined if that write really happens. A write
        inside a `ConditionalBlock` branch does not happen when the other branch is taken, and
        one inside a `LoopRegion` does not happen when the loop runs zero times, so neither may
        be used as evidence. A state qualifies if it dominates every sink of its region and that
        region is the SDFG's root, or the body of a qualifying loop that provably runs at least
        once (`runs_at_least_once`). A `ReturnBlock` anywhere disqualifies the whole SDFG,
        because a return nested inside a region leaves before any later state runs. False
        refusals are acceptable here, false accepts are not.

        :param inner_sdfg: The SDFG whose unconditionally executed states are wanted.
        """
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
        """Whether ``loop`` provably runs its body at least once on every entry: constant bounds a positive stride
        reaches, and no break or continue inside (velocity's three-neighbour accumulation, ``for k in range(3)``)."""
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

        # NOTE: The current implementation of this function assumes that there is no
        #   recursive propagation of the change in strides needed.

        # Check if we have the simple cases, i.e. there is nothing to do.
        if isinstance(inner_desc, data.Scalar):
            return
        elif isinstance(inner_desc, data.Array) and inner_desc.shape == (1,):
            return

        # We now compute the new strides and shape of the inner data descriptor. Since we already
        #  know that the inner data and what is passed from the outside is the same, we use this
        #  information. We will simply set strides/shape to what it is on the outside. To avoid
        #  side effects we will create new unique symbols such that there is no clash.
        #  This function will return the new strides/shape but it will update the symbol mapping
        #  and the symbol registry of the mapped SDFG.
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

                    # Now we need the type of the new symbol.
                    if str(outer_value) in outer_sdfg.symbols:
                        # The symbol is known in the parent SDFG, so use that type.
                        new_inner_value_type = outer_sdfg.symbols[str(outer_value)]
                    else:
                        # NOTE: This code is copied from `SDFGState.add_nested_sdfg()`, according
                        #   to the description this is not a very good implementation.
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

        # NOTE: This will also update dependent quantities such as the total size. However,
        #   because the inner data is not allocated (since it is passed from the outside),
        #   this should not be a problem.
        inner_desc.set_shape(
            new_shape=tuple(new_inner_shape),
            strides=tuple(new_inner_strides),
        )


def writes_conditionally(state: SDFGState, edge: graph.MultiConnectorEdge) -> bool:
    """Whether the write ``edge`` makes may not happen. A copy out of an access node runs whenever the state does, so
    it is conditional only if a write into that node is; inlining a nest leaves the copy marked dynamic regardless."""
    src = edge.src
    if not edge.data.dynamic:
        return False
    if not isinstance(src, nodes.AccessNode):
        return True
    writes = data_in_edges(state, src)
    return not writes or any(e.data.dynamic for e in writes)
