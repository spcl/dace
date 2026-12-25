# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""State fusion transformation"""

import warnings

from dace import data as dt
from dace import graphlib as nx
from dace import memlet, properties, sdfg, subsets, symbolic
from dace.config import Config
from dace.libraries.standard.nodes.reduce import Reduce
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.state import ControlFlowRegion, SDFGState, SymbolResolver, is_read, is_written
from dace.sdfg.utils import data_in_edges
from dace.sdfg.validation import InvalidSDFGEdgeError
from dace.symbolic import Truth
from dace.transformation import transformation
from dace.transformation.interstate.state_fusion import (
    MATCH_ERRORS,
    StateFusion,
    is_fusible_state_shape,
    is_start_block,
    top_level_nodes,
)


def producers_disjoint(state: SDFGState, scope: dict, name: str, facts) -> bool:
    """Whether the top-level producers of ``name`` in ``state`` write pairwise provably disjoint subsets."""
    written = []
    for node in state.data_nodes():
        if node.data != name or scope[node] is not None:
            continue
        for edge in state.in_edges(node):
            if edge.data.is_empty():
                continue
            subset = edge.data.get_dst_subset(edge, state)
            if subset is None:
                return False
            written.append(subset)
    return all(subsets.intersects(a, b, facts) is Truth.FALSE for i, a in enumerate(written) for b in written[i + 1 :])


def overlapping_writers(
    first_state: SDFGState, writers: list[nodes.AccessNode], second_state: SDFGState, rewrites: list, facts
) -> list[nodes.AccessNode]:
    """First-state writers whose writes may overlap the second-state rewrites."""
    return [
        n
        for n in writers
        if StateFusionExtended.memlets_intersect(first_state, [n], False, second_state, rewrites, False, facts)
    ]


def state_node_order(state: SDFGState) -> dict[nodes.Node, int]:
    """Position of each node of ``state`` in ``state.nodes()``."""
    return {node: i for i, node in enumerate(state.nodes())}


def in_state_order(state: SDFGState, node_iter, order: dict[nodes.Node, int] | None = None) -> list[nodes.Node]:
    """Deterministic state order for a collection of nodes of ``state``.

    Node and name hashing is process-randomized, while match decisions and edge insertion order depend on it.
    Ordering by a shared position map also avoids repeated linear ``node_id`` scans.
    """
    # One shared position map avoids repeated O(n) node_id scans during a fixpoint.
    if order is None:
        order = state_node_order(state)
    return sorted(node_iter, key=order.__getitem__)


def is_read_view_binding(state: SDFGState, owner_sdfg: sdfg.SDFG, node: nodes.Node) -> bool:
    """Whether ``node`` is a View whose only incoming data edge binds it to the viewed data.

    That binding is not a write, so a read-only View is not a state output or WAR/WAW endpoint. A written-through
    View has a second real in-edge and is kept.
    """
    if not isinstance(node, nodes.AccessNode) or not isinstance(owner_sdfg.arrays.get(node.data), dt.View):
        return False
    data_in = data_in_edges(state, node)
    return len(data_in) == 1 and sdutil.get_view_edge(state, node) is data_in[0]


def read_consumers(state: SDFGState, owner_sdfg: sdfg.SDFG, node: nodes.AccessNode) -> list[nodes.Node]:
    """The nodes reading ``node`` in ``state``. A View is a pointer, so its read happens where the view is consumed."""
    consumers: list[nodes.Node] = []
    pending = [e.dst for e in state.out_edges(node)]
    for consumer in pending:
        if (
            isinstance(consumer, nodes.AccessNode)
            and isinstance(owner_sdfg.arrays.get(consumer.data), dt.View)
            and state.out_degree(consumer) > 0
        ):
            pending.extend(e.dst for e in state.out_edges(consumer))
        else:
            consumers.append(consumer)
    return consumers


def mismatched_data_edges(state: SDFGState, owner_sdfg):
    """Yield edges of ``state`` whose ``memlet.data`` matches neither memlet-path endpoint nor connectors.

    Resolves memlet-path endpoints as the SDFG validator does and skips tasklet/map/nested endpoints and
    structures, which higher-level checks handle.
    """
    for eid, e in enumerate(state.edges()):
        if e.data is None or e.data.is_empty() or e.data.data is None:
            continue
        name = e.data.data
        # Resolve memlet-path endpoints like the validator: write-through edges name the outer array
        # at the path end, not the immediate scratch source.
        try:
            path = state.memlet_path(e)
            path_src, path_dst = path[0].src, path[-1].dst
        except (ValueError, StopIteration, AssertionError, KeyError):
            path_src, path_dst = e.src, e.dst
        src_an = path_src if isinstance(path_src, nodes.AccessNode) else None
        dst_an = path_dst if isinstance(path_dst, nodes.AccessNode) else None
        if src_an is None and dst_an is None:
            continue
        # Structures use memlet.data as the root with connector member access; skip them.
        if any(an is not None and isinstance(owner_sdfg.arrays.get(an.data), dt.Structure) for an in (src_an, dst_an)):
            continue
        # A copy names one side in memlet.data and the other in other_subset: match either end.
        src_match = src_an is not None and (name == src_an.data or name == e.src_conn)
        dst_match = dst_an is not None and (name == dst_an.data or name == e.dst_conn)
        if not (src_match or dst_match):
            yield eid, e, src_an, dst_an, name


@transformation.explicit_cf_compatible
@properties.make_properties
class StateFusionExtended(StateFusion):
    """State fusion extended to RAW and WAW dependencies with empty-memlet happens-before edges.

    Matches the source in the first state to the sink in the second and links their subgraphs. If permissive,
    also applies when potential memory hazards are created.
    """

    #: Ordered, unlike the base class's: the components decide the order of the recorded happens-before edges.
    node_collection: type = list

    aggressive_merges = properties.Property(
        dtype=bool,
        default=False,
        desc=(
            "Also fuse where the plain rules refuse but an equivalent merge exists: an edge assignment out of a "
            "start state moves to a new empty predecessor, and a transient built from disjoint slices is no reuse. "
            "Off by default (main's behaviour); canonicalization turns it on."
        ),
    )

    order_array_seeds = properties.Property(
        dtype=bool,
        default=False,
        desc=(
            "Fuse a WCR into an array the first state wrote, ordered after that writer. Off by default: early on it "
            "merges the states a wavefront reconstruction keeps apart (seidel_2d); canonicalization turns it on "
            "in the late fusion rounds."
        ),
    )

    strict_validate = properties.Property(
        dtype=bool,
        default=False,
        desc=(
            "Run ``sdfg.validate()`` after ``apply`` (paranoid debug mode). When ``False`` (the default in hot "
            "paths), only a cheap structural check on the fused state runs -- catches the historical bug class "
            "(orphan nodes, mismatched ``memlet.data``) without paying the full-SDFG-validate cost. The cheap "
            "check is *always* on; this knob only adds the full validate on top."
        ),
    )

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._connections_to_make = []
        # Mode of the last can_be_applied, replayed by apply.
        self._matched_permissive = False
        self._side_effect_cache: dict[tuple[SDFGState, bool], bool] | None = None
        self._shape_cache: dict[SDFGState, bool] | None = None
        self._resolver: SymbolResolver | None = None

    @property
    def connections_to_make(self):
        return self._connections_to_make

    @property
    def side_effect_cache(self) -> dict[tuple[SDFGState, bool], bool] | None:
        """``(state, permissive) -> blocked`` side-effect verdicts; ``None`` disables caching."""
        return self._side_effect_cache

    @side_effect_cache.setter
    def side_effect_cache(self, cache: dict[tuple[SDFGState, bool], bool] | None) -> None:
        self._side_effect_cache = cache

    @property
    def shape_cache(self) -> dict[SDFGState, bool] | None:
        """``state -> is_fusible_state_shape`` verdicts; ``None`` disables caching.

        Valid across probes whose only changes are fusions, since a fused state keeps the well-formed parts' shape.
        """
        return self._shape_cache

    @shape_cache.setter
    def shape_cache(self, cache: dict[SDFGState, bool] | None) -> None:
        self._shape_cache = cache

    @property
    def resolver(self) -> SymbolResolver | None:
        """The resolver shared by the probes and fusions of one caller; ``None`` resolves each probe on its own.
        :meth:`fuse` updates it, so it stays valid while the caller only fuses."""
        return self._resolver

    @resolver.setter
    def resolver(self, resolver: SymbolResolver | None) -> None:
        self._resolver = resolver

    def state_facts(self, state: SDFGState) -> symbolic.Facts:
        """The facts that hold in ``state``."""
        return (SymbolResolver() if self._resolver is None else self._resolver).facts_at(state)

    def _check_all_paths(
        self,
        first_state: SDFGState,
        second_state: SDFGState,
        match_nodes: dict[nodes.AccessNode, nodes.AccessNode],
        nodes_first: list[nodes.AccessNode],
        nodes_second: list[nodes.AccessNode],
        first_read: bool,
        second_read: bool,
    ) -> bool:
        for node_a in nodes_first:
            succ_a = first_state.successors(node_a)
            for node_b in nodes_second:
                if all(self.has_path(first_state, second_state, match_nodes, sa, node_b) for sa in succ_a):
                    return True
        # No match path: overlap is a hazard.
        if StateFusionExtended.memlets_intersect(
            first_state,
            nodes_first,
            first_read,
            second_state,
            nodes_second,
            second_read,
            self.state_facts(second_state),
        ):
            return False
        return True

    def _check_paths(
        self,
        first_state: SDFGState,
        second_state: SDFGState,
        match_nodes: dict[nodes.AccessNode, nodes.AccessNode],
        nodes_first: list[nodes.AccessNode],
        nodes_second: list[nodes.AccessNode],
        first_read: bool,
        second_read: bool,
    ) -> bool:
        # A hazard is covered when dataflow reproduces the interstate ordering through a collapsed
        # match node. Any match suffices (order-independent verdict); requiring every pair would cost
        # a BFS per triple. Unproved cases fall through to the memlet-overlap check.
        for match, second_match in match_nodes.items():
            # Every first-state writer must reach the match and every second-state node be reached:
            # using any on the first side misses unordered sibling writers and is unsound.
            if not all(nx.has_path(first_state._nx, first_node, match) for first_node in nodes_first):
                continue
            if all(nx.has_path(second_state._nx, second_match, second_node) for second_node in nodes_second):
                return True

        # Not ordered by dataflow: only overlap is a hazard.
        return not StateFusionExtended.memlets_intersect(
            first_state,
            nodes_first,
            first_read,
            second_state,
            nodes_second,
            second_read,
            self.state_facts(second_state),
        )

    def state_blocks_fusion(self, state: SDFGState, sdfg, permissive: bool) -> bool:
        """Whether a side effect in ``state`` refuses fusion, memoized in :attr:`side_effect_cache` when set."""
        key = (state, permissive)
        cache = self.side_effect_cache
        if cache is not None and key in cache:
            return cache[key]
        blocked = StateFusionExtended.state_has_side_effect_node(state, sdfg) or (
            not permissive
            and any(
                isinstance(node, (nodes.LibraryNode, nodes.NestedSDFG)) and node.has_side_effects(sdfg)
                for node in state.nodes()
            )
        )
        if cache is not None:
            cache[key] = blocked
        return blocked

    def state_shape_fusible(self, state: SDFGState, sdfg) -> bool:
        """:func:`is_fusible_state_shape`, memoized in :attr:`shape_cache` when set."""
        cache = self.shape_cache
        if cache is None:
            return is_fusible_state_shape(state, sdfg)
        if state not in cache:
            cache[state] = is_fusible_state_shape(state, sdfg)
        return cache[state]

    @staticmethod
    def state_has_side_effect_node(state: SDFGState, sdfg) -> bool:
        """Whether ``state`` or a nested SDFG holds a side-effecting tasklet or library node.

        Such nodes rely on interstate ordering that fusion collapses into intra-state dataflow order.
        """
        for node in state.nodes():
            if isinstance(node, nodes.Tasklet) and node.has_side_effects(sdfg):
                return True
            if isinstance(node, nodes.LibraryNode) and node.has_side_effects(sdfg):
                return True
            if isinstance(node, nodes.NestedSDFG):
                for nested_state in node.sdfg.states():
                    if StateFusionExtended.state_has_side_effect_node(nested_state, node.sdfg):
                        return True
        return False

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        # Keep recorded connections alive for apply.
        self.connections_to_make.clear()
        self._matched_permissive = permissive
        # One resolver per probe when the caller shares none.
        owned = self._resolver is None
        if owned:
            self._resolver = SymbolResolver()
        try:
            if self.check_fusible(graph, sdfg, permissive):
                return True
        except MATCH_ERRORS as e:
            # Unexpected library-invariant failure on a structurally accepted match is an upstream
            # defect: refuse and warn instead of silently disabling fusion.
            warnings.warn(f"{type(self).__name__}: refusing match, unexpected subgraph: {e!r}")
        finally:
            if owned:
                self._resolver = None
        # Never leave a partial recorder: apply would wire incomplete happens-before edges.
        self.connections_to_make.clear()
        return False

    def assignments_need_no_predecessor(self, graph, first_state: SDFGState) -> bool:
        # Moving an empty first state only duplicates an empty predecessor.
        return self.aggressive_merges and not first_state.is_empty() and is_start_block(graph, first_state)

    def check_fusible(self, graph, sdfg, permissive: bool) -> bool:
        first_state: SDFGState = self.first_state
        second_state: SDFGState = self.second_state

        if not self.control_flow_allows_fusion(graph, first_state, second_state):
            return False

        # Side-effecting nodes rely on interstate order that fusion turns into dataflow order;
        # keep the cheap structural refusals first. Non-permissive also refuses side-effecting
        # library or nested nodes whose dependencies fusion cannot see.
        if self.state_blocks_fusion(first_state, sdfg, permissive) or self.state_blocks_fusion(
            second_state, sdfg, permissive
        ):
            return False

        # Structural well-formedness of both states is required even in permissive mode.
        if not self.state_shape_fusible(first_state, sdfg) or not self.state_shape_fusible(second_state, sdfg):
            return False

        if not permissive:
            # Strict mode that inhibits state fusion if Python callbacks are involved
            if Config.get_bool("frontend", "dont_fuse_callbacks"):
                for node in first_state.data_nodes() + second_state.data_nodes():
                    if node.data == "__pystate":
                        return False

            # Reused non-view transient: multiple first-state producers feeding the same name cannot
            # be cross-bound safely by an ordering edge. Distinct values must refuse; disjoint
            # producers or a single sink chain may unify with aggressive_merges.
            first_scope = first_state.scope_dict()

            # A node only empty ordering edges enter writes nothing: it is a later read of the one value, no producer
            def _has_data_write(n):
                ies = first_state.in_edges(n)
                return any(e.data is not None and not e.data.is_empty() for e in ies)

            first_producers: dict[str, int] = {}
            for n in first_state.data_nodes():
                if first_scope[n] is None and _has_data_write(n):
                    first_producers[n.data] = first_producers.get(n.data, 0) + 1
            # A write only inside a first-state scope has no top-level node to reorder or merge with.
            top_writes = {
                n.data for n in first_state.data_nodes() if first_scope[n] is None and is_written(first_state, n)
            }
            scoped_writes = {
                n.data for n in first_state.data_nodes() if first_scope[n] is not None and is_written(first_state, n)
            }
            if (scoped_writes - top_writes) & {n.data for n in second_state.data_nodes()}:
                return False
            second_scope = second_state.scope_dict()
            # Scoped accesses of the second state cannot merge with top-level nodes either.
            second_top = {n.data for n in second_state.data_nodes() if second_scope[n] is None}
            second_scoped = {n.data for n in second_state.data_nodes() if second_scope[n] is not None} - second_top
            if second_scoped & (top_writes | scoped_writes):
                return False
            # A scoped read entered only by empty ordering edges has no top-level ordering endpoint.
            second_scoped_memory_reads = {
                n.data
                for n in second_state.data_nodes()
                if second_scope[n] is not None and all(e.data.is_empty() for e in second_state.in_edges(n))
            }
            if second_scoped_memory_reads & (top_writes | scoped_writes):
                return False
            first_top = {n.data for n in first_state.data_nodes() if first_scope[n] is None}
            first_scoped_reads = {
                n.data for n in first_state.data_nodes() if first_scope[n] is not None and is_read(first_state, n)
            }
            if (first_scoped_reads - first_top) & {
                n.data
                for n in second_state.data_nodes()
                if any(not e.data.is_empty() for e in second_state.in_edges(n))
            }:
                return False
            second_writes = {
                n.data for n in second_state.data_nodes() if second_scope[n] is None and is_written(second_state, n)
            }
            for dname in second_writes:
                desc = sdfg.arrays.get(dname)
                if desc is None or not desc.transient or isinstance(desc, dt.View):
                    continue
                if first_producers.get(dname, 0) < 2:
                    continue
                if not self.aggressive_merges:
                    return False
                # A read in the second state binds to one node, which has to come after every producer: the producers
                # that are sinks of the first state become one node, and every other producer already reaches one
                producers = [
                    n
                    for n in first_state.data_nodes()
                    if n.data == dname and first_scope[n] is None and _has_data_write(n)
                ]
                sinks = [n for n in producers if first_state.out_degree(n) == 0]
                ordered = bool(sinks) and all(any(nx.has_path(first_state._nx, n, t) for t in sinks) for n in producers)
                # Overlapping producers are one value too once a single sink follows all of them: the last write
                if not (ordered and len(sinks) == 1) and not producers_disjoint(
                    first_state, first_scope, dname, sdfg.facts()
                ):
                    return False
                if not any(is_read(second_state, n) for n in second_state.data_nodes() if n.data == dname):
                    continue
                if not ordered:
                    return False
                if len(sinks) > 1:
                    self.connections_to_make.append(("unify", sinks, []))

            # Components and contents are put in deterministic state order; share one position map per state.
            first_order = state_node_order(first_state)
            second_order = state_node_order(second_state)
            first_cc = sorted(
                (
                    in_state_order(first_state, cc, first_order)
                    for cc in nx.weakly_connected_components(first_state._nx)
                ),
                key=lambda cc: first_order[cc[0]],
            )
            second_cc = sorted(
                (
                    in_state_order(second_state, cc, second_order)
                    for cc in nx.weakly_connected_components(second_state._nx)
                ),
                key=lambda cc: second_order[cc[0]],
            )

            # Source/sink data nodes in state order; read-view bindings are not writes.
            top1, top2 = top_level_nodes(first_state), top_level_nodes(second_state)
            # The second state's facts hold for both: the edge assigns no name the first state uses.
            facts = self.state_facts(second_state)
            first_input = in_state_order(
                first_state, [n for n in first_state.source_nodes() if isinstance(n, nodes.AccessNode)], first_order
            )
            first_input_set = set(first_input)
            first_output = in_state_order(
                first_state,
                [
                    n
                    for n in top1
                    if isinstance(n, nodes.AccessNode)
                    and n not in first_input_set
                    and not is_read_view_binding(first_state, sdfg, n)
                ],
                first_order,
            )
            first_output_set = set(first_output)
            second_input = in_state_order(
                second_state, [n for n in second_state.source_nodes() if isinstance(n, nodes.AccessNode)], second_order
            )
            second_input_set = set(second_input)
            second_output = in_state_order(
                second_state,
                [
                    n
                    for n in top2
                    if isinstance(n, nodes.AccessNode)
                    and n not in second_input_set
                    and not is_read_view_binding(second_state, sdfg, n)
                ],
                second_order,
            )
            second_output_set = set(second_output)

            # Hoisted name -> nodes map avoids rescanning per race check.
            first_input_by_data: dict[str, list[nodes.AccessNode]] = {}
            for n in first_input:
                first_input_by_data.setdefault(n.data, []).append(n)
            first_output_by_data: dict[str, list[nodes.AccessNode]] = {}
            for n in first_output:
                first_output_by_data.setdefault(n.data, []).append(n)
            second_output_by_data: dict[str, list[nodes.AccessNode]] = {}
            for n in second_output:
                second_output_by_data.setdefault(n.data, []).append(n)

            # WCR implicitly reads the prior seed. If the first state writes an array the second
            # accumulates, order its sources after the seed writer or refuse. Transient scalar seeds
            # always fuse; array seeds require order_array_seeds.
            first_written: dict[str, list] = {}
            first_writers: dict[str, list[nodes.AccessNode]] = {}
            for n in first_output:
                for e in first_state.in_edges(n):
                    if e.data is not None and not e.data.is_empty():
                        ss = e.data.get_dst_subset(e, first_state) or e.data.subset
                        if ss is not None:
                            first_written.setdefault(n.data, []).append(ss)
                            first_writers.setdefault(n.data, []).append(n)
            second_sources = second_state.source_nodes()
            for e in second_state.edges() if first_written else ():
                if e.data is None or e.data.wcr is None or e.data.data not in first_written:
                    continue
                wsub = e.data.get_dst_subset(e, second_state) or e.data.subset
                if wsub is not None and all(
                    subsets.intersects(wsub, fs, facts) is Truth.FALSE for fs in first_written[e.data.data]
                ):
                    continue
                seed = sdfg.arrays[e.data.data]
                accumulated = second_state.memlet_path(e)[-1].dst
                seed_ok = (isinstance(seed, dt.Scalar) and seed.transient) or (
                    self.order_array_seeds and isinstance(seed, dt.Array) and not isinstance(seed, dt.View)
                )
                if (
                    not seed_ok
                    or not isinstance(accumulated, nodes.AccessNode)
                    or accumulated not in top2
                    or not any(
                        nx.has_path(second_state._nx, i, accumulated) for i in second_sources if i is not accumulated
                    )
                ):
                    return False
                self.connections_to_make.append(
                    ("seed", list(dict.fromkeys(first_writers[e.data.data])), [accumulated])
                )

            # WAR into a pure sink cannot be ordered after the read, so refuse unless the write value
            # already flows from first-produced data. Only real data writers count as producers;
            # ordering-only empty edges are happens-before sinks, not dataflow origins.
            first_out_data = {n.data for n in first_output if _has_data_write(n)}
            # Top-level first-state readers, used to order reads before second-state overwrites.
            first_read_subsets: dict[str, list] = {}
            first_readers: dict[str, list[nodes.AccessNode]] = {}
            for rn in first_state.data_nodes():
                if first_scope[rn] is not None:
                    continue
                for re in first_state.out_edges(rn):
                    # Fall back to the other memlet side for single-sided copies, as memlets_intersect does.
                    ss = re.data.get_src_subset(re, first_state)
                    if ss is None:
                        ss = re.data.get_dst_subset(re, first_state)
                    if ss is not None:
                        first_read_subsets.setdefault(rn.data, []).append(ss)
                        first_readers.setdefault(rn.data, []).append(rn)

            # WAR: first readers must be ordered before overlapping second-state writes via an
            # empty happens-before edge (no node merge). Exemption requires a path from every
            # first reader to a real first-produced producer; name-only or empty-sink matches are
            # unsound.
            def ordering_endpoints(readers) -> list[nodes.Node] | None:
                """Where each reader's read completes, deduplicated.

                A read happens at its consumer; a scope entry maps to its exit and a library node to its outputs.
                Returns ``None`` when a scope entry has no exit.
                """
                endpoints = []
                for rn in readers:
                    for cons in read_consumers(first_state, sdfg, rn):
                        if isinstance(cons, nodes.EntryNode):
                            cons = next(
                                (v for v in first_state.scope_children()[cons] if isinstance(v, nodes.ExitNode)), None
                            )
                            if cons is None:
                                return None
                        elif isinstance(cons, nodes.LibraryNode):
                            # Library validation counts every edge as an input/output, so order through the
                            # library node's outputs instead of attaching an edge to the node itself.
                            succs = [se.dst for se in first_state.out_edges(cons)]
                            endpoints.extend(succs or [cons])
                            continue
                        endpoints.append(cons)
                return list(dict.fromkeys(endpoints))

            def _ordered_by_existing_dataflow(consumers, we) -> bool:
                # Start the path at each consumer: starting at the access node can exempt a sibling
                # consumer that never reaches the producer.
                if not consumers:
                    return False
                for a in nx.ancestors(second_state._nx, we.src) | {we.src}:
                    if not isinstance(a, nodes.AccessNode) or a.data not in first_out_data:
                        continue
                    if second_state.in_degree(a) != 0:
                        continue  # rewritten in the second state: not a merge point
                    # ``a`` merges with the one producer its read selects, not with whichever the read reaches
                    producers = [n for n in first_output if n.data == a.data and _has_data_write(n)]
                    if not producers or not all(
                        nx.has_path(first_state._nx, c, p) for c in consumers for p in producers
                    ):
                        continue
                    # A read disjoint from every producer never merges, so nothing orders it after the first state.
                    if StateFusionExtended.memlets_intersect(
                        first_state, producers, False, second_state, [a], True, facts
                    ):
                        return True
                return False

            for wnode in second_output:
                if wnode.data not in first_read_subsets:
                    continue
                # Consumers depend only on the readers; compute lazily on first write edge.
                consumers, have_consumers = None, False
                for we in second_state.in_edges(wnode):
                    wsub = we.data.get_dst_subset(we, second_state)
                    if wsub is None:
                        wsub = we.data.get_src_subset(we, second_state)
                    if wsub is None:
                        continue
                    if not have_consumers:
                        consumers = ordering_endpoints(first_readers[wnode.data])
                        have_consumers = True
                    if _ordered_by_existing_dataflow(consumers, we):
                        continue
                    if any(
                        subsets.intersects(wsub, rs, facts) is not Truth.FALSE for rs in first_read_subsets[wnode.data]
                    ):
                        # Order every reader consumer before the write. Scope entries become their matching
                        # exits so the ordering edge stays outside the scope instead of dragging the second
                        # state into it.
                        if consumers is None:
                            return False
                        if consumers:
                            self.connections_to_make.append(("war", consumers, [wnode]))
                        break

            def war_ordered(writers: list[nodes.AccessNode]) -> bool:
                """Whether recorded edges order every writer after the first state's reads of its container."""
                return self.aggressive_merges and all(
                    any(
                        kind == "war" and any(n.data == w.data and nx.has_path(second_state._nx, n, w) for n in seconds)
                        for kind, _, seconds in self.connections_to_make
                    )
                    for w in writers
                )

            # Find source/sink (data) nodes by connected component
            first_cc_input = [[n for n in cc if n in first_input_set] for cc in first_cc]
            first_cc_output = [[n for n in cc if n in first_output_set] for cc in first_cc]
            second_cc_input = [[n for n in cc if n in second_input_set] for cc in second_cc]
            second_cc_output = [[n for n in cc if n in second_output_set] for cc in second_cc]

            # All paths through one access node imply sequential SDFG semantics.
            first_output_names = {node.data for node in first_output}
            second_input_names = {node.data for node in second_input}

            # A matching container spanning multiple first-state components is ambiguous.
            matches = first_output_names & second_input_names
            # Count component appearances in one pass.
            cc_appearances: dict[str, int] = {}
            for cc in first_cc_output:
                for dname in {n.data for n in cc}:
                    cc_appearances[dname] = cc_appearances.get(dname, 0) + 1
            if any(cc_appearances.get(match, 0) > 1 for match in matches):
                return False

            # Recreate fused component correspondences, then check hazards.
            resulting_ccs: list[CCDesc] = StateFusionExtended.find_fused_components(
                first_cc_input, first_cc_output, second_cc_input, second_cc_output
            )

            # Leaf instances depend only on the first state; compute lazily.
            first_instances: dict[str, list[nodes.AccessNode]] | None = None

            def merged_instance(name: str, read: nodes.AccessNode) -> nodes.AccessNode:
                nonlocal first_instances
                if first_instances is None:
                    first_instances = {}
                    for x in reversed(list(nx.topological_sort(first_state._nx))):
                        if isinstance(x, nodes.AccessNode):
                            first_instances.setdefault(x.data, []).append(x)
                # The same choice as ``fuse``, whose order this check proves through that node
                instances = first_instances[name]
                if name in second_output_by_data:
                    return instances[0]
                # A read held apart by an ordering edge merges with no instance that edge would close a cycle through
                holders = [
                    holder
                    for kind, firsts, seconds in self.connections_to_make
                    if kind in ("war", "waw") and any(nx.has_path(second_state._nx, read, n) for n in seconds)
                    for holder in firsts
                ]
                free = [i for i in instances if not any(nx.has_path(first_state._nx, i, h) for h in holders)]
                return StateFusionExtended.merge_instance(free or instances, first_state, second_state, read, facts)

            # Check for data races
            for fused_cc in resulting_ccs:
                # Write-Write hazard - data is output of both first and second
                # states, without a read in between
                write_write_candidates = (fused_cc.first_outputs & fused_cc.second_outputs) - fused_cc.second_inputs

                # First-match-wins bind: keep names and candidates in deterministic state order.
                cc_matches = sorted(fused_cc.first_outputs & fused_cc.second_inputs)
                # Sort candidates once per component.
                cc_second_inputs = (
                    in_state_order(second_state, fused_cc.second_input_nodes, second_order) if cc_matches else []
                )
                match_nodes: dict[nodes.AccessNode, nodes.AccessNode] = {}
                for match in cc_matches:
                    read, *others = [n for n in cc_second_inputs if n.data == match]
                    instance = merged_instance(match, read)
                    # fuse binds every source read to the first instance chosen.
                    if any(merged_instance(match, other) is not instance for other in others):
                        return False
                    match_nodes[instance] = read

                # A path from first write to second write means no hazard.
                for cand in sorted(write_write_candidates):
                    nodes_first = first_output_by_data.get(cand, [])
                    nodes_second = second_output_by_data.get(cand, [])

                    # A path through match nodes in both states means no conflict.
                    if not self._check_paths(
                        first_state, second_state, match_nodes, nodes_first, nodes_second, False, False
                    ):
                        if not self.aggressive_merges:
                            return False
                        # Last writer wins: overlapping first writers go before the second's.
                        overlapping = overlapping_writers(first_state, nodes_first, second_state, nodes_second, facts)
                        self.connections_to_make.append(("read_before", overlapping, nodes_second))
                        continue
                    # A WAR edge onto a match prevents merging, so an overlap needs its own WAW edge.
                    if any(
                        kind == "war" for kind, *_ in self.connections_to_make
                    ) and StateFusionExtended.memlets_intersect(
                        first_state, nodes_first, False, second_state, nodes_second, False, facts
                    ):
                        self.connections_to_make.append(("waw", nodes_first, nodes_second))
                # A merged read orders only upstream first writers before downstream second writers;
                # refuse any other overlapping pair.
                for cand in sorted((fused_cc.first_outputs & fused_cc.second_outputs) & fused_cc.second_inputs):
                    merged = [(a, b) for a, b in match_nodes.items() if a.data == cand]
                    seconds = [n for n in fused_cc.second_output_nodes if n.data == cand]
                    for w1 in first_output_by_data.get(cand, []):
                        for w2 in seconds:
                            # Every writer into w2 must follow the read, not only one.
                            if any(
                                nx.has_path(first_state._nx, w1, a)
                                and all(
                                    e.data.is_empty() or nx.has_path(second_state._nx, b, e.src)
                                    for e in second_state.in_edges(w2)
                                )
                                for a, b in merged
                            ):
                                continue
                            if StateFusionExtended.memlets_intersect(
                                first_state, [w1], False, second_state, [w2], False, facts
                            ):
                                return False

                first_inout = fused_cc.first_inputs | fused_cc.first_outputs
                sorted_first_inout = sorted(first_inout)  # Hoisted across components.
                for other_cc in resulting_ccs:
                    # Same-component read-write check.
                    if other_cc is fused_cc:
                        # Checking for potential Read-Write data races
                        for d in sorted_first_inout:
                            if d in other_cc.second_outputs:
                                # Empty ordering-only inputs do not write.
                                nodes_second = [
                                    n
                                    for n in second_output_by_data.get(d, [])
                                    if any(not e.data.is_empty() for e in second_state.in_edges(n))
                                ]
                                if not nodes_second:
                                    continue
                                # Read-write race.
                                if d in fused_cc.first_inputs:
                                    nodes_first = first_input_by_data.get(d, [])
                                else:
                                    nodes_first = []
                                for n2 in nodes_second:
                                    for e in second_state.in_edges(n2):
                                        path = second_state.memlet_path(e)
                                        src = path[0].src
                                        if src in second_input and src.data in fused_cc.first_outputs:
                                            for n1 in fused_cc.first_output_nodes:
                                                if n1.data == src.data:
                                                    for n0 in nodes_first:
                                                        if not nx.has_path(first_state._nx, n0, n1):
                                                            return False
                                # Multi-output access node: all first-state paths must reach the second-state source.
                                if not war_ordered(nodes_second) and not self._check_all_paths(
                                    first_state, second_state, match_nodes, nodes_first, nodes_second, True, False
                                ):
                                    return False

                                # Same-component WAR is handled by the recorder above.

                        continue
                    # Cross-component overlap is a potential read-write or write-write race.
                    for d in sorted_first_inout:
                        if d in other_cc.second_outputs:
                            # Refuse overlapping cross-component accesses.
                            nodes_second = second_output_by_data.get(d, [])
                            # Cross-component WAR is recorded above. For write-write overlap keep both writers
                            # distinct and add first-write -> second-write so reordering cannot flip the last writer.
                            if d in fused_cc.first_outputs:
                                nodes_first = overlapping_writers(
                                    first_state, first_output_by_data.get(d, []), second_state, nodes_second, facts
                                )
                                if nodes_first:
                                    self.connections_to_make.append(("waw", nodes_first, nodes_second))

                # Read-after-write: ensure paths from first-state inputs lead to second-state outputs.
                second_inout = (fused_cc.first_inputs | fused_cc.first_outputs) & fused_cc.second_outputs
                for inout in sorted(second_inout):
                    nodes_first = [n for n in match_nodes if n.data == inout]
                    read_first = [n for n in nodes_first if first_state.out_degree(n) > 0]
                    if read_first:
                        # A rewritten container read by the first state binds to that node; order writers after reads.
                        writers = second_output_by_data.get(inout, [])
                        endpoints = ordering_endpoints(read_first) if self.aggressive_merges else None
                        if not endpoints or not writers:
                            return False
                        self.connections_to_make.append(("read_before", endpoints, writers))
                        continue

                    # A path from first read to second write means no hazard.
                    nodes_first = in_state_order(
                        first_state,
                        {n for n in fused_cc.first_input_nodes + fused_cc.first_output_nodes if n.data == inout},
                        first_order,
                    )
                    nodes_second = in_state_order(
                        second_state, {n for n in fused_cc.second_output_nodes if n.data == inout}, second_order
                    )

                    # A path through match nodes in both states means no conflict.
                    if not self._check_paths(
                        first_state, second_state, match_nodes, nodes_first, nodes_second, True, False
                    ):
                        # Writes are ordered by write-write checks; reads require recorded WAR ordering.
                        reads = any(is_read(first_state, n) for n in nodes_first)
                        if not self.aggressive_merges or (reads and not war_ordered(nodes_second)):
                            return False

                # Multiple first outputs of one container must bind unambiguously to the second state.
                if len(fused_cc.first_output_nodes) > len(fused_cc.first_outputs):
                    for inpnode in fused_cc.second_input_nodes:
                        found = None
                        for outnode in fused_cc.first_output_nodes:
                            if outnode.data != inpnode.data:
                                continue
                            if StateFusionExtended.memlets_intersect(
                                first_state, [outnode], False, second_state, [inpnode], True, facts
                            ):
                                # Multiple matches are allowed only when ordered by a path; otherwise ambiguous.
                                if found is not None:
                                    if nx.has_path(first_state.nx, outnode, found):
                                        # Found is a descendant, continue
                                        continue
                                    elif nx.has_path(first_state.nx, found, outnode):
                                        # New node is a descendant, set as found
                                        found = outnode
                                    else:
                                        # No path: ambiguous match
                                        return False
                                found = outnode

            # Ordering edges keep reads non-sources; merges order WAW rewrites, and rewrites fed by
            # their own read use that read's merge.
            rewritten = [
                n
                for n in second_output
                if n.data in first_out_data
                and not any(i.data == n.data and nx.has_path(second_state._nx, i, n) for i in second_input)
            ]
            for kind, _, targets in self.connections_to_make:
                if kind not in ("war", "waw"):
                    continue
                for source in second_input:
                    if (
                        source.data in first_output_by_data
                        and source.data not in first_out_data
                        and any(source is t or nx.has_path(second_state._nx, source, t) for t in targets)
                        and any(nx.has_path(second_state._nx, source, w) for w in rewritten)
                    ):
                        return False
        return True

    def apply(self, graph: ControlFlowRegion, sdfg):
        # Replay can_be_applied in the matched mode to populate connections_to_make. A False
        # verdict is incomplete, so decline rather than wire partial happens-before edges.
        if self.can_be_applied(graph, self.expr_index, sdfg, permissive=self._matched_permissive):
            self.fuse(graph, sdfg)

    def fuse(self, graph: ControlFlowRegion, sdfg) -> None:
        """Fuse the matched states; the caller's ``can_be_applied`` already accepted them and completed
        ``connections_to_make``.
        """
        first_state: SDFGState = self.first_state
        second_state: SDFGState = self.second_state

        # Asked before the graph changes: after the fusion both states' accesses run where the second state did. An
        # empty first state goes away and leaves the second state's facts as they are.
        facts = None
        if not first_state.is_empty():
            facts = self.state_facts(second_state)
            if self._resolver is not None:
                self._resolver.fuse_states(first_state, second_state)

        self.fuse_edge(graph, first_state, second_state)
        if self.fuse_empty_state(graph, first_state, second_state):
            return

        # Normal case: both states are non-empty.

        # Snapshot preexisting memlet.data violations so the post-check blames only this merge.
        preexisting = {(e.src, e.dst, name) for _, e, _, _, name in mismatched_data_edges(first_state, sdfg)}
        preexisting |= {(e.src, e.dst, name) for _, e, _, _, name in mismatched_data_edges(second_state, sdfg)}

        # Unify disjoint producers read by the second state.
        for kind, producers, _ in self.connections_to_make:
            if kind != "unify":
                continue
            keep = producers[0]
            for other in producers[1:]:
                sdutil.change_edge_dest(first_state, other, keep)
                first_state.remove_node(other)

        top2 = top_level_nodes(second_state)

        # Exclude Views from common-node merging to avoid double edges.
        second_mid = [
            x
            for x in list(nx.topological_sort(second_state._nx))
            if isinstance(x, nodes.AccessNode)
            and second_state.out_degree(x) > 0
            and not isinstance(sdfg.arrays.get(x.data), dt.View)
        ]

        # Merge second state into first; keep reverse topological order of first-state access nodes.
        sdict = first_state.scope_dict()
        order = [
            x
            for x in reversed(list(nx.topological_sort(first_state._nx)))
            if isinstance(x, nodes.AccessNode) and sdict[x] is None
        ]
        # Seeded accumulations order their sources; WAW edges skip seeded nodes to avoid cycles.
        seeded = {n for kind, _, second_nodes in self.connections_to_make if kind == "seed" for n in second_nodes}
        second_sources = [n for n in top2 if second_state.in_degree(n) == 0]
        for node in second_state.nodes():
            if isinstance(node, nodes.NestedSDFG):
                node.sdfg.parent = first_state

            # A node may already have been added while wiring ordering edges.
            if node not in first_state._nodes:
                first_state.add_node(node)

        # Add all nodes before wiring hazards.
        for node in second_state.nodes():
            # Wire false-dependency ordering edges on the second-state source leading to each
            # hazard node. True RAW dependencies are handled by common-node merging below.
            for kind, first_nodes, second_nodes in self.connections_to_make:
                if kind == "waw" and node in seeded:
                    continue
                if node in second_nodes:
                    for i in second_sources:
                        if kind in ("seed", "read_before") and isinstance(i, nodes.AccessNode):
                            # Order through the source's consumers; for a library consumer the source takes the edge.
                            for j in first_nodes:
                                for k in dict.fromkeys(e.dst for e in second_state.out_edges(i)):
                                    if j not in first_state._nodes or not nx.has_path(second_state._nx, k, node):
                                        continue
                                    # A copy into an access node runs with its source; a view is only a pointer
                                    copied = isinstance(k, nodes.AccessNode) and not isinstance(
                                        sdfg.arrays.get(k.data), dt.View
                                    )
                                    target = i if copied or isinstance(k, nodes.LibraryNode) else k
                                    if not first_state.edges_between(j, target):
                                        first_state.add_order(j, target)
                            continue
                        # Use explicit reachability: all_nodes_between returns an empty set when DFS hits
                        # another sink, wrongly skipping the ordering edge.
                        if i is not node and not nx.has_path(second_state._nx, i, node):
                            continue
                        # A Reduce consumes inputs by count, so order through it and keep the source read plain.
                        targets = [i]
                        if i is not node and isinstance(i, nodes.AccessNode):
                            reduces = [
                                e.dst
                                for e in second_state.out_edges(i)
                                if isinstance(e.dst, Reduce) and nx.has_path(second_state._nx, e.dst, node)
                            ]
                            if reduces and len(reduces) == second_state.out_degree(i):
                                targets = list(dict.fromkeys(reduces))
                        for j in first_nodes:
                            if j in first_state._nodes:
                                for target in targets:
                                    first_state.add_order(j, target)
        for src, src_conn, dst, dst_conn, data in second_state.edges():
            first_state.add_edge(src, src_conn, dst, dst_conn, data)

        top = top_level_nodes(first_state)

        # Merge common data nodes.
        merged_nodes = set()
        # Per container: nodes that took a first-state instance, ordered behind it later.
        absorbed: dict[str, list[nodes.AccessNode]] = {}
        # Per container: first-state instance bound by the first source read.
        bound: dict[str, nodes.AccessNode] = {}
        second_writes = {n.data for n in second_state.data_nodes() if is_written(second_state, n)}
        for node in second_mid:
            # Merge only top-level nodes.
            if node not in top2:
                continue

            # Snapshots may list removed nodes; check membership before querying to avoid KeyError.
            candidates = [
                x
                for x in order
                if x.data == node.data and x in top and x not in merged_nodes and x in first_state._nodes
            ]
            source_node = first_state.in_degree(node) == 0

            # Connect every memlet-intersecting candidate for non-sources; a read held only by
            # ordering edges still binds to its container value.
            held_read = not source_node and all(e.data.is_empty() for e in second_state.in_edges(node))
            if held_read and node.data in bound and not nx.has_path(first_state._nx, bound[node.data], node):
                # A source read binds to the first instance at the state boundary unless that closes
                # a cycle; then it is ordered behind it below.
                n = bound[node.data]
                sdutil.change_edge_src(first_state, node, n)
                sdutil.change_edge_dest(first_state, node, n)
                first_state.remove_node(node)
                continue
            if not source_node:
                # Do not merge same-name writers flagged by a WAW hazard: keep both AccessNodes
                # distinct so the wired ordering edge preserves their distinct source values.
                node_waw_flagged = any(
                    node in second_nodes
                    for kind, first_nodes, second_nodes in self.connections_to_make
                    if kind == "waw"
                )
                took = False
                for cand in candidates:
                    if node_waw_flagged and is_written(first_state, cand):
                        continue
                    if StateFusionExtended.memlets_intersect(
                        first_state, [cand], False, second_state, [node], True, facts
                    ):
                        if nx.has_path(first_state._nx, cand, node):  # Do not create cycles
                            continue
                        sdutil.change_edge_src(first_state, cand, node)
                        sdutil.change_edge_dest(first_state, cand, node)
                        first_state.remove_node(cand)
                        took = True
                        # Record the removed node so stale snapshots cannot re-select it and query its
                        # deleted adjacency.
                        merged_nodes.add(cand)
                if took:
                    absorbed.setdefault(node.data, []).append(node)
                    if held_read:
                        # The held read now carries the boundary value for sibling reads.
                        bound.setdefault(node.data, node)
                elif second_state.out_degree(node) > 0:
                    # Unmerged reads stay behind writers of overlapping/rewritten containers that the WAW
                    # check expected the merge to order.
                    rewrites = [
                        n for n in second_state.data_nodes() if n.data == node.data and is_written(second_state, n)
                    ]
                    # A source held only by an ordering edge can miss its merge with the last valid instance.
                    counted = (
                        next((c for c in candidates if not nx.has_path(first_state._nx, c, node)), None)
                        if second_state.in_degree(node) == 0
                        else None
                    )
                    writers = [
                        c
                        for c in candidates
                        if is_written(first_state, c)
                        and (
                            c is counted
                            or StateFusionExtended.memlets_intersect(
                                first_state, [c], False, second_state, rewrites, False, facts
                            )
                            or StateFusionExtended.memlets_intersect(
                                first_state, [c], False, second_state, [node], True, facts
                            )
                        )
                    ]
                    for m in [*absorbed.get(node.data, []), *writers]:
                        if not nx.has_path(first_state._nx, node, m) and not nx.has_path(first_state._nx, m, node):
                            first_state.add_nedge(m, node, memlet.Memlet())
                continue

            if node.data in bound:
                # Every source read binds to the instance the first read took at the state boundary.
                n = bound[node.data]
            elif len(candidates) == 0:
                continue
            elif node.data in second_writes:
                # If the second state also writes the container, merge with the topologically last
                # instance expected by the WAW check.
                n = candidates[0]
            else:
                n = StateFusionExtended.merge_instance(candidates, first_state, second_state, node, facts)

            sdutil.change_edge_src(first_state, node, n)
            sdutil.change_edge_dest(first_state, node, n)
            first_state.remove_node(node)
            merged_nodes.add(n)
            absorbed.setdefault(n.data, []).append(n)
            bound.setdefault(n.data, n)

        self.drop_second_state(graph, first_state, second_state)

        self.connections_to_make.clear()

        # The edges above order whole states. Each moves onto the accesses that may meet, so it blocks no fusion.
        # Imported here: the passes package imports the fusions.
        from dace.transformation.passes.canonicalize.redundant_ordering_edge_elimination import drop_unguarding_edges

        drop_unguarding_edges(first_state)

        # Cheap post-merge structural check; strict_validate adds full SDFG validation.
        self._post_apply_check(first_state, preexisting)

    def _post_apply_check(self, fused_state: SDFGState, preexisting) -> None:
        """Cheap structural validation of the fused state: acyclic graph and consistent ``memlet.data``.

        :param preexisting: mismatched-edge triples already present in the inputs, which must not raise.
        :raises InvalidSDFGEdgeError: when the merge introduced a cycle or mismatch.
        """
        ssdfg = fused_state.sdfg
        state_id = ssdfg.node_id(fused_state) if fused_state in ssdfg.nodes() else 0

        # The fused state must stay a DAG: ordering edges point forward and RAW merges guard cycles.
        if not nx.is_directed_acyclic_graph(fused_state._nx):
            raise InvalidSDFGEdgeError(
                "StateFusionExtended produced a cyclic state: the RAW/WAR/WAW ordering edges "
                "cannot be linearized (unsolvable dependency combination)",
                ssdfg,
                state_id,
                None,
            )

        for eid, e, src_an, dst_an, name in mismatched_data_edges(fused_state, ssdfg):
            if (e.src, e.dst, name) in preexisting:
                continue
            raise InvalidSDFGEdgeError(
                f"StateFusionExtended produced an invalid edge: memlet.data={name!r} "
                f"does not match src={(src_an.data if src_an is not None else None)!r} or "
                f"dst={(dst_an.data if dst_an is not None else None)!r}",
                ssdfg,
                state_id,
                eid,
            )

        if self.strict_validate:
            ssdfg.validate()
