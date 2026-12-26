# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""This module contains classes that implement a map->for loop transformation."""

import ast
import copy
from typing import TYPE_CHECKING, Optional

import dace
from dace import dtypes, properties, subsets, symbolic
from dace.data import Scalar, View
from dace.memlet import Memlet
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg import graph as gr
from dace.sdfg import utils as sdutil
from dace.sdfg.state import LoopRegion
from dace.transformation import transformation
from dace.transformation.dataflow.trivial_map_elimination import inline_freed_nested_sdfgs

if TYPE_CHECKING:
    from dace.transformation.interstate.multistate_inline import OuterNames


def dynamic_range_ref(sdfg: SDFG, memlet: Memlet) -> str:
    """SDFG-level expression that reads the single value a dynamic map range carries on ``memlet``.

    The result is spliced into a ``LoopRegion``'s init / condition / update statement, which is
    PYTHON source over SDFG names -- not C++. A ``Scalar`` has no indexable dimension there: its
    value is the bare name (this is what ``InterstateEdgeUnparser._Name`` lowers, and what the
    frontend itself emits for ``for i in range(n1 - 1, N, n3)`` with a scalar ``n1``). Subscripting
    it instead (``n1[0]``) breaks TWICE -- the emitted C++ indexes a by-value ``int64_t n1``, and
    any later pass that re-reads the statement into a symbolic map range carries a
    ``Subscript(n1, 0)`` term into every expression derived from it, including array shapes.

    An ``Array`` keeps the ``cpp_array_expr`` form: a single element of one is genuinely a
    subscript, and it is what ``InterstateEdgeUnparser._Subscript`` expects.

    :param sdfg: SDFG owning ``memlet``'s descriptor.
    :param memlet: Memlet on the dynamic map range's input edge.
    :return: Source text reading that value.
    """
    from dace.codegen.targets.cpp import cpp_array_expr

    if isinstance(sdfg.arrays[memlet.data], Scalar):
        return memlet.data
    return cpp_array_expr(sdfg, memlet)


def _wcr_index_is_data_dependent(subset: subsets.Subset, containing_sdfg: SDFG) -> bool:
    """A WCR write whose index references a symbol that is DYNAMICALLY ASSIGNED from data
    within ``containing_sdfg`` (present in ``symbols`` but not ``free_symbols``, e.g. an
    interstate-edge ``bin = min(compute_bin_ret[0], bins - 1)``) is an INDIRECT scatter --
    a data-dependent gather/bincount index, not an iteration variable or a program
    parameter. Iteration variables (map params / loop vars) and free program symbols
    (``N``, ``npt``, ``bins``) index a structured reduction and are NOT data-dependent."""
    internal = {str(s) for s in containing_sdfg.symbols} - {str(s) for s in containing_sdfg.free_symbols}
    return bool({str(s) for s in subset.free_symbols} & internal)


def _map_body_has_data_dependent_wcr(graph: SDFGState, map_entry: nodes.MapEntry) -> bool:
    """True iff the map's body carries a surviving WCR write with a data-dependent (indirect)
    index anywhere in its scope, including inside nested SDFGs (see
    :meth:`MapToForLoop.can_be_applied`)."""
    scope = graph.scope_subgraph(map_entry)
    for node in scope.nodes():
        if not isinstance(node, nodes.NestedSDFG):
            continue
        for sub in node.sdfg.all_sdfgs_recursive():
            for state in sub.states():
                for e in state.edges():
                    m = e.data
                    if m is not None and m.data is not None and m.wcr is not None:
                        written = m.get_dst_subset(e, state)
                        if written is not None and _wcr_index_is_data_dependent(written, sub):
                            return True
    return False


def writes_scanned_segments(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Whether the body of ``entry`` writes at an offset it reads from a prefix sum whose segments no fact states: the
    iterations own disjoint segments (a lifted counter's), and nothing on the lowered loop shows it."""
    # Import cycle: the analyses import the transformations package
    from dace.libraries.standard.nodes.scan import Scan
    from dace.transformation.passes.analysis import array_facts

    sdfg = state.sdfg
    ranks: dict[str, bool] = {}

    def unstated(name: str) -> bool:
        """Whether ``name`` is an array a scan of ``sdfg`` fills and no fact at ``state`` orders."""
        if name not in ranks:
            scans = [writer for writer, e in array_facts.write_edges(sdfg, name) if isinstance(e.src, Scan)]
            ranks[name] = bool(scans) and not (
                any(
                    fact.kind is symbolic.FactKind.ORDER and fact.width != 0
                    for fact in array_facts.facts_at(sdfg, state, [name])
                )
                # The scan may share the state of the map that reads it
                or array_facts.scan_segments([scans[0], *array_facts.preceding_chain(scans[0])[0]], scans[0], name)
            )
        return ranks[name]

    for node in state.scope_subgraph(entry).nodes():
        if not isinstance(node, nodes.NestedSDFG):
            continue
        sources = {e.dst_conn: state.memlet_path(e)[0].src for e in state.in_edges(node) if not e.data.is_empty()}
        arrays = {c: src.data for c, src in sources.items() if isinstance(src, nodes.AccessNode)}
        # What the body itself shows comes first: ``unstated`` walks the whole SDFG, once per map probed
        if not writes_at_offsets_from(node, set(arrays)):
            continue
        ranked = {c for c, name in arrays.items() if unstated(name)}
        if ranked and writes_at_offsets_from(node, ranked):
            return True
    return False


def writes_at_offsets_from(node: nodes.NestedSDFG, connectors: set[str]) -> bool:
    """Whether the body of ``node`` writes at an offset it assigns from what it reads through ``connectors``."""
    nested = list(node.sdfg.all_sdfgs_recursive())
    reads = [
        (name, {str(s) for s in symbolic.symbols_in_ast(ast.parse(value))})
        for inner in nested
        for edge in inner.all_interstate_edges()
        for name, value in edge.data.assignments.items()
    ] + [
        (name, {str(s) for s in symbolic.pystr_to_symbolic(value).free_symbols})
        for inner in nested[1:]
        for name, value in inner.parent_nsdfg_node.symbol_mapping.items()
    ]
    # An inner counter adds its own rank to the outer one's: every symbol assigned from an offset is one
    offsets: set[str] = set()
    while grown := {name for name, used in reads if used & (connectors | offsets)} - offsets:
        offsets |= grown
    return bool(offsets) and any(
        offsets & {str(s) for s in subset.free_symbols}
        for inner in nested
        for inner_state in inner.states()
        for access in inner_state.data_nodes()
        for edge in inner_state.in_edges(access)
        if (subset := edge.data.get_dst_subset(edge, inner_state)) is not None
    )


def proven_beyond_loops(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Whether ``entry``'s parallelism is a proof LoopToMap cannot redo on the lowered loop: a range read from data,
    a reduction scattered through a computed index, segments a prefix sum starts and no fact states, or a reduction the
    program declares at the map's exit. A hint is never trusted: a wavefront front's independence LoopToMap proves
    again on the loop."""
    return (
        # The loop's bounds would be no integers fixed before it, which no proof analyzes
        any(not conn.startswith("IN_") for conn in entry.in_connectors)
        # A computed index (``np.add.at``) has no affine accumulator to re-prove
        or _map_body_has_data_dependent_wcr(state, entry)
        # A segment's start is a data read, opaque to the dependence test without the segments' fact
        or writes_scanned_segments(state, entry)
        # The boundary form a lift would make
        or any(e.data.wcr is not None for e in state.out_edges(state.exit_node(entry)))
    )


@properties.make_properties
class MapToForLoop(transformation.SingleStateTransformation):
    """Implements the Map to for-loop transformation.

    Takes a map and enforces a sequential schedule by transforming it
    into a LoopRegion. The map's body is wrapped in a NestedSDFG holding the LoopRegion, and the
    wrapping NSDFG is flattened via
    :class:`~dace.transformation.interstate.expand_nested_sdfg_inputs.ExpandNestedSDFGInputs`
    + :class:`~dace.transformation.interstate.multistate_inline.InlineMultistateSDFG`
    so the LoopRegion lands directly at the parent CFR. Only where the inliner refuses (a map nested
    in another map scope cannot hold a LoopRegion) the wrapper stays.

    Sequentializing a map is always LEGAL, reductions included, so by default the
    only refusal is the structural one (a single map parameter). Canonicalization keeps
    the maps whose parallelism it cannot prove again on the loop, with ``keep_external_proofs``.
    """

    map_entry = transformation.PatternNode(nodes.MapEntry)

    loop_region: LoopRegion | None = None

    #: The nested SDFG wrapping the map body, set by ``apply`` and cleared when the wrapper is inlined.
    nsdfg: SDFG | None = None

    #: State holding the dataflow that stayed outside the loop, set by ``apply``. When
    #: the wrapper is inlined that is a fresh successor of the state passed in, not the state itself.
    target_state: SDFGState | None = None

    #: Set by a sweep that changes nothing between two applications: the names of the SDFG are collected once then.
    keep_names: bool = False
    names: Optional["OuterNames"] = None

    keep_external_proofs = properties.Property(
        dtype=bool,
        default=False,
        desc="Refuse a map whose parallelism LoopToMap cannot prove again on the lowered loop: one whose range reads "
        "data, one whose body scatters a reduction through a data-dependent index, one that writes the segments a prefix "
        "sum starts when no fact states them, and one that reduces at its exit.",
    )

    inline_freed = properties.Property(
        dtype=bool,
        default=True,
        desc="Inline the nested SDFGs right under the map, which the loop leaves outside every scope. Off for a "
        "caller that inlines them itself.",
    )

    @staticmethod
    def annotates_memlets():
        return True

    @classmethod
    def expressions(cls) -> list[gr.OrderedDiGraph[nodes.Node, None]]:  # type: ignore[override]  # base returns SubgraphViews
        return [sdutil.node_path_graph(cls.map_entry)]

    def can_be_applied(  # type: ignore[override]  # narrows the graph type
        self, graph: SDFGState, expr_index: int, sdfg: SDFG, permissive: bool = False
    ) -> bool:
        # Only uni-dimensional maps are accepted.
        if len(self.map_entry.map.params) > 1:
            return False

        if self.keep_external_proofs and proven_beyond_loops(graph, self.map_entry):
            return False

        return True

    def _copy_boundary_views(
        self, graph: SDFGState, nsdfg_node: nodes.NestedSDFG, nsdfg: SDFG, nstate: SDFGState
    ) -> None:
        """Repair boundary Views left dangling by ``nest_state_subgraph``.

        ``nest_state_subgraph`` copies a boundary AccessNode's descriptor verbatim. For a
        View feeding (or fed by) the map that becomes a View descriptor inside the nested
        SDFG with no view edge -- an invalid, dangling view. Restore it: import the viewed
        array as the real boundary connector and rebuild ``viewed -> view`` inside, so the
        node keeps its View semantics (the ``an -> view`` pair is copied, not flattened).
        """
        views = [
            n
            for n in nstate.nodes()
            if isinstance(n, nodes.AccessNode)
            and isinstance(nsdfg.arrays.get(n.data), View)
            and sdutil.get_view_edge(nstate, n) is None
        ]
        for vnode in views:
            vname = vnode.data
            is_input = nstate.in_degree(vnode) == 0  # a read view with no inner producer
            if is_input:
                bedges = [e for e in graph.in_edges(nsdfg_node) if e.dst_conn == vname]
            else:
                bedges = [e for e in graph.out_edges(nsdfg_node) if e.src_conn == vname]
            if len(bedges) != 1:
                continue
            bedge = bedges[0]
            outer_view = bedge.src if is_input else bedge.dst
            if not (isinstance(outer_view, nodes.AccessNode) and isinstance(outer_view.desc(graph.sdfg), View)):
                continue
            oedge = sdutil.get_view_edge(graph, outer_view)
            viewed = sdutil.get_view_node(graph, outer_view)
            if oedge is None or viewed is None:
                continue

            # Import the viewed array as the real (non-transient) boundary data; the crossing
            # view becomes an internal view of it.
            vdesc = copy.deepcopy(graph.sdfg.arrays[viewed.data])
            vdesc.transient = False
            newname = nsdfg.add_datadesc(viewed.data, vdesc, find_new_name=True)
            nsdfg.arrays[vname].transient = True

            # Rebuild the view edge inside, mirroring the outer edge's direction/connectors.
            inner_viewed = nstate.add_access(newname)
            vmem = copy.deepcopy(oedge.data)
            vmem.data = newname
            if oedge.dst is outer_view:  # viewed -> view
                nstate.add_edge(inner_viewed, oedge.src_conn, vnode, oedge.dst_conn, vmem)
            else:  # view -> viewed
                nstate.add_edge(vnode, oedge.src_conn, inner_viewed, oedge.dst_conn, vmem)

            # Re-route the boundary to the viewed node and drop the view connector.
            bmem = Memlet.from_array(viewed.data, graph.sdfg.arrays[viewed.data])
            graph.remove_edge(bedge)
            if is_input:
                nsdfg_node.add_in_connector(newname)
                graph.add_edge(viewed, None, nsdfg_node, newname, bmem)
                nsdfg_node.remove_in_connector(vname)
            else:
                nsdfg_node.add_out_connector(newname)
                graph.add_edge(nsdfg_node, newname, viewed, None, bmem)
                nsdfg_node.remove_out_connector(vname)

    def apply(self, graph: SDFGState, sdfg: SDFG) -> tuple[nodes.NestedSDFG, SDFGState]:  # type: ignore[override]  # narrows the graph type
        """Applies the transformation and returns a tuple with the new nested
        SDFG node and the main state in the for-loop."""

        # Avoid import loop
        from dace.transformation.helpers import nest_state_subgraph
        from dace.transformation.interstate.expand_nested_sdfg_inputs import ExpandNestedSDFGInputs
        from dace.transformation.interstate.multistate_inline import InlineMultistateSDFG, OuterNames

        names = None
        if self.keep_names:
            # A nested SDFG lowered in between changed the labels below this one: only the last SDFG's names are kept
            if self.names is None or self.names.sdfg is not sdfg:
                self.names = OuterNames(sdfg)
            names = self.names
            names.discard(graph)

        # Retrieve map entry and exit nodes.
        map_entry = self.map_entry
        map_exit = graph.exit_node(map_entry)
        self.target_state = graph

        loop_idx = map_entry.map.params[0]
        loop_from, loop_to, loop_step = map_entry.map.range[0]

        # The nested SDFGs right under the map: the loop leaves them outside every scope
        freed = [n for n in graph.scope_children()[map_entry] if isinstance(n, nodes.NestedSDFG)]

        # Turn the map scope into a nested SDFG
        node = nest_state_subgraph(sdfg, graph, graph.scope_subgraph(map_entry))

        nsdfg: SDFG = node.sdfg
        nstate = nsdfg.nodes()[0]
        assert isinstance(nstate, SDFGState)

        # A View that crossed the nesting boundary was copied in as a View descriptor with
        # no view edge -> a dangling view. Import its viewed node as the real boundary
        # connector and rebuild ``viewed -> view`` inside, so it stays a proper view.
        self._copy_boundary_views(graph, node, nsdfg, nstate)

        # If map range is dynamic, replace loop expressions with memlets
        param_to_edge: dict[str, gr.MultiConnectorEdge[Memlet]] = {}
        for edge in nstate.in_edges(map_entry):
            if edge.dst_conn and not edge.dst_conn.startswith("IN_"):
                param = "__DACE_P%d" % len(param_to_edge)
                repldict = {symbolic.pystr_to_symbolic(edge.dst_conn): param}
                param_to_edge[param] = edge
                loop_from = loop_from.subs(repldict)
                loop_to = loop_to.subs(repldict)
                loop_step = loop_step.subs(repldict)

        def replace_param(param: symbolic.SymbolicType) -> str:
            param = symbolic.symstr(param, cpp_mode=False)
            for p, pval in param_to_edge.items():
                param = param.replace(p, dynamic_range_ref(nsdfg, pval.data))
            return param

        # End of dynamic input range

        # Its iterations stay independent unless the map was already sequential
        parallel = map_entry.map.schedule != dtypes.ScheduleType.Sequential
        # Create a loop inside the nested SDFG
        loop_region = LoopRegion(
            "loop_" + map_entry.map.label,
            f"{loop_idx} < {replace_param(loop_to + 1)}",
            loop_idx,
            f"{loop_idx} = {replace_param(loop_from)}",
            f"{loop_idx} = {loop_idx} + {replace_param(loop_step)}",
        )
        if parallel:
            # The map's class line (a guard it runs under, a proof it was lifted on) holds for its iterations as a loop
            loop_region.specialization_hint = map_entry.specialization_hint
        nsdfg.add_node(loop_region, is_start_block=True)
        nsdfg.remove_node(nstate)
        loop_region.add_node(nstate, is_start_block=True)
        # store as object field for external access
        self.loop_region = loop_region
        # Skip map in input edges
        skipped = []
        for edge in nstate.out_edges(map_entry):
            src_node = nstate.memlet_path(edge)[0].src
            skipped.append(nstate.add_edge(src_node, None, edge.dst, edge.dst_conn, edge.data))
            nstate.remove_edge(edge)

        # Skip map in output edges
        for edge in nstate.in_edges(map_exit):
            dst_node = nstate.memlet_path(edge)[-1].dst
            skipped.append(nstate.add_edge(edge.src, edge.src_conn, dst_node, None, edge.data))
            nstate.remove_edge(edge)

        # Remove nodes from dynamic map range
        nstate.remove_nodes_from([e.src for e in dace.sdfg.dynamic_map_inputs(nstate, map_entry)])
        # Remove scope nodes
        nstate.remove_nodes_from([map_entry, map_exit])

        # An access node right inside the map now copies its container into itself, a no-op that later narrowing
        # turns into a copy between subsets of different shapes: the boundary node goes, the inner one stays
        for edge in skipped:
            src, dst = edge.src, edge.dst
            if not (isinstance(src, nodes.AccessNode) and isinstance(dst, nodes.AccessNode) and src.data == dst.data):
                continue
            if edge.data.other_subset is not None and edge.data.other_subset != edge.data.subset:
                continue
            if nstate.in_degree(src) == 0 and nstate.out_degree(src) == 1:
                nstate.remove_node(src)
            elif nstate.out_degree(dst) == 0 and nstate.in_degree(dst) == 1:
                nstate.remove_node(dst)

        # create object field for external nsdfg access
        self.nsdfg = nsdfg

        # Ensure the SDFG is marked as containing CFG regions
        sdfg.root_sdfg.using_explicit_control_flow = True

        # Flatten the wrapping NSDFG so the resulting LoopRegion
        # ends up directly at the parent CFR. The widening step is
        # the InlineMultistateSDFG prerequisite (its can_be_applied
        # refuses narrowed in/out subsets); both run on the single
        # NSDFG we just created (no SDFG-wide sweep).
        #
        # External-reference preservation: ``InlineMultistateSDFG``
        # calls ``isolate_nested_sdfg`` which splits / renames /
        # removes the state holding the NSDFG. Any external Python
        # references to ``graph`` (the start_block of the parent
        # CFR, predecessor->graph interstate edges, etc.) would
        # become stale. We avoid that by proactively migrating
        # ``graph``'s dataflow content into a fresh successor state
        # ``target_state`` and running expand+inline against THAT
        # state. ``graph`` stays in place as an empty placeholder;
        # the parent CFR sees ``graph -> target_state`` and any
        # external interstate references to ``graph`` remain valid.
        parent_cfr = graph.parent_graph

        expand = ExpandNestedSDFGInputs()
        expand.nested_sdfg = node
        expand.expr_index = 0
        if expand.can_be_applied(graph, 0, sdfg, permissive=False):
            expand.apply(graph, sdfg)
        inline = InlineMultistateSDFG()
        inline.nested_sdfg = node
        inline.expr_index = 0
        # Migrate ONLY once the inline is known to apply. Splitting the state to protect a
        # reference and then not inlining leaves an empty placeholder behind, which any
        # later simplify deletes -- the reference is lost anyway, minus the dataflow.
        if inline.can_be_applied(graph, 0, sdfg, permissive=False):
            target_state = graph
            if parent_cfr is not None:
                was_start = parent_cfr.start_block is graph
                target_state = parent_cfr.add_state(label=f"{graph.label}_for_inline")
                # Move ``graph``'s INTRA-state dataflow to ``target_state``.
                graph.move_contents_to(target_state)
                # Reparent every existing ``graph -> *`` INTERSTATE edge to
                # ``target_state -> *``. Otherwise the placeholder ``graph``
                # would end up with both the new ``graph -> target_state``
                # edge AND the original successor edges, giving it multiple
                # unconditional out-edges that later trip
                # ``control_flow_raising`` (else-not-last) and
                # ``DeadStateElimination`` validation.
                successor_edges = list(parent_cfr.out_edges(graph))
                for e in successor_edges:
                    parent_cfr.remove_edge(e)
                    parent_cfr.add_edge(target_state, e.dst, e.data)
                parent_cfr.add_edge(graph, target_state, dace.InterstateEdge())
                if was_start:
                    parent_cfr.start_block = parent_cfr.node_id(graph)
                self.target_state = target_state
            if names is not None:
                names.add(graph)
                if target_state is not graph:
                    names.add(target_state)
                inline.names = names
            inline.apply(target_state, sdfg)
            # After inline, the NSDFG node is gone and the LoopRegion
            # has been hoisted into the parent CFR. Clear the stale
            # nsdfg reference; ``self.loop_region`` is still valid
            # (it was reparented, not destroyed).
            self.nsdfg = None

        wrapped = self.nsdfg is not None
        if self.inline_freed:
            inline_freed_nested_sdfgs(sdfg, freed, None if wrapped else names)
        if wrapped and names is not None:
            names.add(graph)
        return node, nstate
