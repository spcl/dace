# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""State fusion transformation"""

import warnings

from dace import data as dt
from dace import graphlib as nx
from dace import memlet, properties, sdfg, subsets, symbolic
from dace.config import Config
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.state import ControlFlowRegion, SDFGState, SymbolResolver, is_read, is_written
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
    """The first-state ``writers`` whose writes may overlap the second-state ``rewrites``: only those need ordering
    before them, a disjoint writer stays free to fuse with what the second state runs."""
    return [
        n
        for n in writers
        if StateFusionExtended.memlets_intersect(first_state, [n], False, second_state, rewrites, False, facts)
    ]


def state_node_order(state: SDFGState) -> dict[nodes.Node, int]:
    """Position of every node of ``state`` in ``state.nodes()`` -- the key ``in_state_order`` sorts by."""
    return {node: i for i, node in enumerate(state.nodes())}


def in_state_order(state: SDFGState, node_iter, order: dict[nodes.Node, int] | None = None) -> list[nodes.Node]:
    """Deterministic order for a collection of nodes of ``state``.

    SDFG nodes hash by ``id()``, so iterating a ``set`` of them yields a different order on
    every run (and a ``set`` of *names* varies too, since string hashing is salted per
    process). That matters here because several decisions are first-match-wins over such a
    collection -- which second-state node a match binds to, which match ``_check_paths``
    stops at -- and because the order in which the happens-before edges are recorded is the
    order in which they are inserted into the fused state, which downstream passes see.
    Ordering by position in the state makes all of it reproducible.
    """
    # ``state.node_id`` is a linear scan (graph.py), so ``key=state.node_id`` is O(n) PER
    #  element -- O(n^2) across a call, and this runs several times per ``can_be_applied`` inside
    #  the StateFusionExtended fixpoint (measured: the dominant cost on cloudsc-sized states).
    #  ``node_id`` is exactly the index into ``state.nodes()``, so a one-shot position map gives
    #  the identical order in O(n + m log m).
    #  Callers inside one ``check_fusible`` share ONE map (the state does not change there).
    if order is None:
        order = state_node_order(state)
    return sorted(node_iter, key=order.__getitem__)


def is_read_view_binding(state: SDFGState, owner_sdfg: sdfg.SDFG, node: nodes.Node) -> bool:
    """Whether ``node`` is a View whose only incoming data edge binds it to the data it views.

    That edge makes the View point into the viewed container; it writes nothing. Such a node is
    therefore no write: not an output of its state, not a WAR/WAW endpoint, and not a RAW producer
    either (``apply`` never merges Views). The frontend binds a fresh read view per statement (ICON
    velocity's ``h = ddqz_z_half[:, band, :]``), so counting the binding as a write recorded a false
    WAR and WAW between every two statements that read through the same view name. A View that is
    written through (``producer -> W -> A``) has a second, real in-edge and is kept.
    """
    if not isinstance(node, nodes.AccessNode) or not isinstance(owner_sdfg.arrays.get(node.data), dt.View):
        return False
    data_in = [e for e in state.in_edges(node) if not e.data.is_empty()]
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
    """Yield ``(eid, edge, src_an, dst_an, name)`` for every edge of ``state`` whose
    ``memlet.data`` matches neither memlet-path endpoint nor the edge connectors.

    Mirrors the rule the SDFG validator applies (``validation.py:750``) but evaluated on a single
    state -- O(|edges|) instead of a full-SDFG walk. Tasklet / MapEntry / MapExit / NestedSDFG
    endpoints are skipped: connector-name vs memlet-data alignment for those is enforced by
    higher-level passes and is not the bug class this hunts.
    """
    for eid, e in enumerate(state.edges()):
        if e.data is None or e.data.is_empty() or e.data.data is None:
            continue
        name = e.data.data
        # Resolve the memlet-PATH endpoints, exactly as the authoritative validator does
        # (validation.py:715-718): a write-through edge ``inner_producer -> MapExit`` has
        # ``memlet.data`` naming the OUTER array at the end of the path, not the immediate scratch
        # source. Checking the immediate ``e.src``/``e.dst`` here false-flagged those valid edges
        # (MapFusionVertical's shared-intermediate write-through on nbody / vadv).
        try:
            path = state.memlet_path(e)
            path_src, path_dst = path[0].src, path[-1].dst
        except (ValueError, StopIteration, AssertionError, KeyError):
            path_src, path_dst = e.src, e.dst
        src_an = path_src if isinstance(path_src, nodes.AccessNode) else None
        dst_an = path_dst if isinstance(path_dst, nodes.AccessNode) else None
        if src_an is None and dst_an is None:
            continue
        # Structures: memlet.data is the structure's root, member access via connector. The full
        # SDFG validator special-cases this; skip rather than risk a false positive.
        if any(an is not None and isinstance(owner_sdfg.arrays.get(an.data), dt.Structure) for an in (src_an, dst_an)):
            continue
        # A copy between two AccessNodes ``A[i] -> B[0]`` is recorded with ``memlet.data == 'A'``
        # (one side); the other side lives in ``other_subset``. So this is an OR, not an AND.
        src_match = src_an is not None and (name == src_an.data or name == e.src_conn)
        dst_match = dst_an is not None and (name == dst_an.data or name == e.dst_conn)
        if not (src_match or dst_match):
            yield eid, e, src_an, dst_an, name


@transformation.explicit_cf_compatible
@properties.make_properties
class StateFusionExtended(StateFusion):
    """Implements the state-fusion transformation extended to fuse states with RAW and WAW dependencies.
    An empty memlet is used to represent a dependency between two subgraphs with RAW and WAW dependencies.
    The merge is made by identifying the source in the first state and the sink in the second state,
    and linking the bottom of the appropriate source subgraph in the first state with the top of the
    appropriate sink subgraph in the second state.

    State-fusion takes two states that are connected through a single edge,
    and fuses them into one state. If permissive, also applies if potential memory
    access hazards are created.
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
        # The mode the LAST ``can_be_applied`` ran in, so ``apply``'s recorder replay below can
        # ask the same question the matcher answered. See ``apply``.
        self._matched_permissive = False
        self._side_effect_cache: dict[tuple[SDFGState, bool], bool] | None = None
        self._shape_cache: dict[SDFGState, bool] | None = None
        self._region_facts: dict[ControlFlowRegion, symbolic.Facts] | None = None

    @property
    def connections_to_make(self):
        return self._connections_to_make

    @property
    def side_effect_cache(self) -> dict[tuple[SDFGState, bool], bool] | None:
        """``(state, permissive) -> blocked`` side-effect verdicts; ``None`` = uncached. A caller probing
        many pairs sets a dict and drops the entries of every state a fusion touches."""
        return self._side_effect_cache

    @side_effect_cache.setter
    def side_effect_cache(self, cache: dict[tuple[SDFGState, bool], bool] | None) -> None:
        self._side_effect_cache = cache

    @property
    def shape_cache(self) -> dict[SDFGState, bool] | None:
        """``state -> is_fusible_state_shape`` verdicts; ``None`` = uncached. Set by a caller whose only changes between
        probes are fusions: a fused state keeps the shape of its two well-formed parts (``fuse`` checks it stays a
        DAG), so the entries stay valid."""
        return self._shape_cache

    @shape_cache.setter
    def shape_cache(self, cache: dict[SDFGState, bool] | None) -> None:
        self._shape_cache = cache

    @property
    def region_facts(self) -> dict[ControlFlowRegion, symbolic.Facts] | None:
        """The facts inside each region, shared by the probes of one caller; ``None`` = derived per probe. A state
        fusion changes neither the regions nor the symbols they are derived from."""
        return self._region_facts

    @region_facts.setter
    def region_facts(self, cache: dict[ControlFlowRegion, symbolic.Facts] | None) -> None:
        self._region_facts = cache

    def state_facts(self, state: SDFGState) -> symbolic.Facts:
        """The facts that hold in ``state``: those of its region, as it has no scope of its own."""
        if self._region_facts is None:
            return SymbolResolver().facts_at(state)
        region = state.parent_graph
        if region not in self._region_facts:
            self._region_facts[region] = SymbolResolver().facts_at(state)
        return self._region_facts[region]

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
        # Path not found, check memlets
        if StateFusionExtended.memlets_intersect(
            first_state, nodes_first, first_read, second_state, nodes_second, second_read, self.state_facts(first_state)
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
        # The hazard is covered when the ordering the interstate edge used to give us is
        #  reproduced by dataflow once the states are merged: a first-state node reaches a
        #  second-state node through a node that exists in both, i.e. through one of the
        #  match nodes that the merge collapses into one.
        #
        # NOTE: This used to stop at the FIRST match that had a path in the first state and
        #  decide on that one alone. The verdict then depended on which element a `set`
        #  happened to yield first, so the very same SDFG fused on one run and not on the
        #  next (TSVC `s253`). It also let one ordered node stand in for its unordered
        #  siblings.
        #
        # So: try EVERY candidate and take the first that proves ordering. The verdict is an
        #  ``any`` over candidates, hence independent of the order they are visited in -- which
        #  is what the s253 flake actually needed. (``match_nodes`` is built from a ``sorted``
        #  intersection above, so its order is stable too; this does not rely on that.)
        #
        # Deliberately NOT strengthened to "every (first, second) pair is connected by some
        #  match". That property is stronger than the hazard being covered, and pricing it costs
        #  a BFS per (first_node, second_node, match) triple -- measured 14.8s vs 0.1ms at 160
        #  nodes, which stalled the cloudsc ``pretreat`` phase for over an hour. The weaker
        #  predicate below is the pre-existing semantics, and anything it fails to prove falls
        #  through to the ``memlets_intersect`` check rather than being waved through.
        for match, second_match in match_nodes.items():
            # ``all`` on BOTH sides: a match only covers the hazard if EVERY first-state node
            #  reaches it and EVERY second-state node is reached from its partner. Using ``any``
            #  on the first side is unsound for >= 2 writers -- a sibling writer that does not
            #  reach the match is then left unordered against the second-state write, yet the
            #  fusion is declared safe (silent write-write miscompile). ``all`` == ``any`` for a
            #  single node, so the s253 case this scan fixes is unchanged; a genuinely
            #  multi-writer case that no single match covers falls through to
            #  ``memlets_intersect`` and is rejected on overlap, never waved through.
            if not all(nx.has_path(first_state._nx, first_node, match) for first_node in nodes_first):
                continue
            if all(nx.has_path(second_state._nx, second_match, second_node) for second_node in nodes_second):
                return True

        # Not ordered by dataflow. Only an actual overlap is a hazard.
        return not StateFusionExtended.memlets_intersect(
            first_state, nodes_first, first_read, second_state, nodes_second, second_read, self.state_facts(first_state)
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
        """Whether ``state`` carries a node whose execution has side effects (a Tasklet with
        ``side_effects`` / a callback call, a side-effecting library node, or a nested SDFG that
        contains one). Such a node relies on the ORDER the interstate edge imposes between the two
        states; fusing collapses that to intra-state dataflow order, under which a side-effect node
        with no data dependence tying it to its neighbours could execute in any order (or
        concurrently in a parallel scope), reordering or dropping the effect."""
        for node in state.nodes():
            if isinstance(node, nodes.Tasklet) and node.has_ordered_side_effects(sdfg):
                return True
            if isinstance(node, nodes.LibraryNode) and node.has_ordered_side_effects(sdfg):
                return True
            if isinstance(node, nodes.NestedSDFG):
                for nested_state in node.sdfg.states():
                    if StateFusionExtended.state_has_side_effect_node(nested_state, node.sdfg):
                        return True
        return False

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        # We keep the recorded connections alive, such that `apply()` can use them later.
        self.connections_to_make.clear()
        self._matched_permissive = permissive
        # A probe changes nothing: its checks share the facts of a region when no caller shares them
        owned = self._region_facts is None
        if owned:
            self._region_facts = {}
        try:
            if self.check_fusible(graph, sdfg, permissive):
                return True
        except MATCH_ERRORS as e:
            # Every reproducible shape is refused structurally in ``check_fusible``; a match that
            # still trips a library invariant is an upstream defect. Refuse it, but say so, so a
            # swallowed defect stays visible instead of silently disabling fusion.
            warnings.warn(f"{type(self).__name__}: refusing match, unexpected subgraph: {e!r}")
        finally:
            if owned:
                self._region_facts = None
        # A refused match must never leave a HALF-filled recorder behind: ``apply`` would then wire
        # an incomplete set of happens-before edges, i.e. drop an ordering.
        self.connections_to_make.clear()
        return False

    def assignments_need_no_predecessor(self, graph, first_state: SDFGState) -> bool:
        # An empty first state gains nothing: its predecessor would be the same empty state again.
        return self.aggressive_merges and not first_state.is_empty() and is_start_block(graph, first_state)

    def check_fusible(self, graph, sdfg, permissive: bool) -> bool:
        first_state: SDFGState = self.first_state
        second_state: SDFGState = self.second_state

        if not self.control_flow_allows_fusion(graph, first_state, second_state):
            return False

        # Do not fuse states that carry a side-effect node: state fusion preserves only dataflow
        # order, so a side effect (I/O, a trap guard, a stateful library / MPI call) whose order
        # is guaranteed by the interstate edge -- not by a data dependence -- would be reordered
        # or run concurrently once the two states become one.
        # Below the structural refusals above: this walks both states (and every nested SDFG) and
        # re-parses tasklet code, while they are O(1) edge tests. Independent ANDed refusals, so
        # the order only moves cost.
        # Non-permissive also refuses a library node / nested SDFG with any side effect: they carry
        # dependencies fusion cannot see (tasklet callbacks are governed by dont_fuse_callbacks).
        if self.state_blocks_fusion(first_state, sdfg, permissive) or self.state_blocks_fusion(
            second_state, sdfg, permissive
        ):
            return False

        # Structural well-formedness of BOTH states, above the permissive branch on purpose:
        # permissive relaxes the race checks, not whether the states are shapes ``apply`` can
        # rebuild (it re-runs scope_dict / topological_sort / memlet_path on them).
        if not self.state_shape_fusible(first_state, sdfg) or not self.state_shape_fusible(second_state, sdfg):
            return False

        if not permissive:
            # Strict mode that inhibits state fusion if Python callbacks are involved
            if Config.get_bool("frontend", "dont_fuse_callbacks"):
                for node in first_state.data_nodes() + second_state.data_nodes():
                    if node.data == "__pystate":
                        return False

            # Reused-transient ambiguity: when BOTH states write into the same
            # non-view transient that already carries more than one top-level
            # producer AccessNode in the first state, the two chains feed
            # distinct values into aliased instances of one name, and the
            # merge's common-data-node collapse cross-binds a reader to the
            # wrong producer. Unlike a missing happens-before edge, a
            # wrong-value binding cannot be repaired by an ordering edge, so
            # refuse. Pinned by nbody: the reused mean transient ``__rdo0``
            # accumulates several component writes across successive fusions and
            # the KE reduction ends up reading the wrong one. Producers writing provably
            # disjoint slices build ONE value (lulesh ``b[:, k, c] = ...``): with
            # ``aggressive_merges`` that is no reuse and fuses.
            first_scope = first_state.scope_dict()

            # A node only empty ordering edges enter writes nothing: it is a later read of the one value, no producer
            def _has_data_write(n):
                ies = first_state.in_edges(n)
                return any(e.data is not None and not e.data.is_empty() for e in ies)

            first_producers: dict[str, int] = {}
            for n in first_state.data_nodes():
                if first_scope[n] is None and _has_data_write(n):
                    first_producers[n.data] = first_producers.get(n.data, 0) + 1
            # A container the first state writes only inside a scope reaches the second state through memory
            # alone: no top-level node of the first state carries the write, so the second state's access
            # can be neither merged with it nor ordered after it, and would run concurrently with the scope
            # (crc16's ``c_0``, written in the size-1 kernel the offload wraps around host code and copied to
            # the host after it).
            top_writes = {
                n.data for n in first_state.data_nodes() if first_scope[n] is None and is_written(first_state, n)
            }
            scoped_writes = {
                n.data for n in first_state.data_nodes() if first_scope[n] is not None and is_written(first_state, n)
            }
            if (scoped_writes - top_writes) & {n.data for n in second_state.data_nodes()}:
                return False
            second_scope = second_state.scope_dict()
            # Its mirror images: an access only a scope of the other state holds has no top-level node either, for a
            # read of what the first state wrote or a first-state read of what the second state writes.
            second_top = {n.data for n in second_state.data_nodes() if second_scope[n] is None}
            second_scoped = {n.data for n in second_state.data_nodes() if second_scope[n] is not None} - second_top
            if second_scoped & (top_writes | scoped_writes):
                return False
            # A scoped node only empty edges enter reads memory inside the scope; a top-level node of its container
            # (one after the scope, say) orders nothing before it (jfnk_bratu's ``Q[0] = -F / beta`` read ``beta``
            # inside its map before the fused ``beta = sqrt(s)`` wrote it).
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

            # Get connected components. `weakly_connected_components` hands back `set`s, so
            #  both the components and their contents are put in state order, see
            #  `in_state_order()`.
            # Hoisted: one node-position map per state, shared by every ordering below. Neither
            #  state changes for the rest of this check.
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

            # Find source/sink (data) nodes, again in state order rather than in `set` order.
            # A read view's binding edge is not a write, so such a View is no output of its state,
            # see ``is_read_view_binding``.
            top1, top2 = top_level_nodes(first_state), top_level_nodes(second_state)
            # The states are consecutive, so what holds in the first holds in the second
            facts = self.state_facts(first_state)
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

            # Hoisted: name -> nodes, in the SAME order as the lists above. The race checks below
            # are O(#cc^2) and each used to re-scan the whole list for one name.
            first_input_by_data: dict[str, list[nodes.AccessNode]] = {}
            for n in first_input:
                first_input_by_data.setdefault(n.data, []).append(n)
            first_output_by_data: dict[str, list[nodes.AccessNode]] = {}
            for n in first_output:
                first_output_by_data.setdefault(n.data, []).append(n)
            second_output_by_data: dict[str, list[nodes.AccessNode]] = {}
            for n in second_output:
                second_output_by_data.setdefault(n.data, []).append(n)

            # WCR is a read-modify-write: an accumulate ``a(+)= ...`` implicitly READS
            # the prior (seed) value of ``a``. If the FIRST state WRITES an array the
            # SECOND state then WCR-accumulates (overlapping subset), the implicit seed
            # read is not an edge, so a later MapFusion / topological reorder could run the
            # accumulate before the seed init, zeroing the result (covariance /
            # correlation ``mean[:] = 0.0; mean(+)= data[...]``). A transient scalar seed
            # (``tmp = 0`` before ``tmp(+)= ...``) fuses: every second-state source leading
            # to the accumulated node (for a source AccessNode, its consumers) is ordered
            # after the seed writer, refused when no source leads there. With ``order_array_seeds`` an
            # array seed is ordered the same way; any other seeded container keeps its states apart.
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

            # Write-after-read into a sink: a second-state write to an element the
            # first state reads, landing on a pure sink (no outgoing edges), cannot be
            # ordered after that read by a dependency edge (the edge would have to
            # target the read), so it is refused for now -- per write edge, and
            # exempting writes whose value flows from data the first state produced (a
            # ``read -> ... -> write`` path orders them safely).
            #
            # ``first_out_data`` for the ``flows_from_first`` exemption must
            # only include AccessNodes whose in-edges are REAL data writes.
            # Empty-memlet edges added by a PRIOR fusion's ``connections_to_make``
            # encode happens-before, not data flow, so an empty-edge-only
            # AccessNode is a happens-before sink, not a producer; counting it
            # in ``first_out_data`` falsely exempts a downstream WAR. Pinned by
            # the peeled-pattern test (peeled chain's empty edge to remainder's
            # ``B`` source previously fooled the check into accepting the
            # racy merged+remainder fusion).
            first_out_data = {n.data for n in first_output if _has_data_write(n)}
            # Top-level first-state readers of each array (node + read subset). Used to
            # order first-state reads BEFORE a second-state overwrite (WAR anti-dep).
            first_read_subsets: dict[str, list] = {}
            first_readers: dict[str, list[nodes.AccessNode]] = {}
            for rn in first_state.data_nodes():
                if first_scope[rn] is not None:
                    continue
                for re in first_state.out_edges(rn):
                    # Fall back to the other side, as ``memlets_intersect`` does: a
                    # single-sided memlet on an AccessNode->AccessNode copy (e.g.
                    # ``Memlet('Tm[0:8]')`` on ``A -> Tm``, naming only the dst) leaves
                    # ``src_subset`` None, and without the fallback the first-state READ of
                    # ``A`` would never be recorded and the WAR silently missed.
                    ss = re.data.get_src_subset(re, first_state)
                    if ss is None:
                        ss = re.data.get_dst_subset(re, first_state)
                    if ss is not None:
                        first_read_subsets.setdefault(rn.data, []).append(ss)
                        first_readers.setdefault(rn.data, []).append(rn)

            # WAR (write-after-read / anti-dependency): the first state READS ``d`` and the
            # second state WRITES an overlapping element of ``d``. The read must see the OLD
            # value, so every first-state reader of ``d`` must be ordered BEFORE the
            # second-state writer. Since ``d`` is a false (anti) dependency -- no data flows
            # read->write -- a happens-before empty edge (first-reader -> second-writer) is
            # the correct fix; no node merge. Recorded here, wired in ``apply``.
            #
            # Exemption: when the write VALUE already flows from first-produced data, the
            # existing dataflow orders the read before the write -- add no edge. This must be
            # a PATH property, not a name match: the exempting ancestor has to be a
            # second-state SOURCE (only those merge with the first state's producer, which is
            # what creates the ordering path) whose data the first state really writes, AND
            # every first-state reader of ``d`` must actually reach that producer. A global
            # name-only test wrongly exempts (a) a read sitting in a different first-state
            # connected component than the producer, and (b) a transient the SECOND state
            # itself re-writes -- both silent WAR miscompiles. ``first_out_data`` counts only
            # REAL data writers; an empty-memlet happens-before sink from a prior fusion is
            # not a producer (peeled-pattern regression).
            def ordering_endpoints(readers) -> list[nodes.Node] | None:
                """Where each reader's READ actually completes, deduplicated.

                The read happens at the consumer, not at the access node, and a scope entry
                stands in for its exit (an edge out of an entry is *inside* the scope, which
                would drag the second state's subgraph in with it). ``None`` means a scope
                had no exit, so no endpoint exists and the caller must refuse.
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
                            # A library node's own ``validate`` pins its degree by counting EVERY
                            # edge -- ``Reduce``: "must have one output" -- so an ordering edge
                            # hung off it is read as a second output. That miscount is shared by
                            # ~20 library nodes, so route around it rather than fix one: the
                            # node's outputs complete no earlier than the node, which makes them
                            # equivalent ordering endpoints and needs no library change at all.
                            succs = [se.dst for se in first_state.out_edges(cons)]
                            endpoints.extend(succs or [cons])
                            continue
                        endpoints.append(cons)
                return list(dict.fromkeys(endpoints))

            def _ordered_by_existing_dataflow(consumers, we) -> bool:
                # The read completes at the reader's CONSUMER, so the path has to start
                # there too. Starting at the access node asks whether it reaches the producer
                # through ANY ONE of its outgoing branches, which says nothing about its
                # sibling consumers: in correlation, `data -> Reduce -> ... -> mean` exempted
                # the sibling `data -> subtract map`, whose WAR edge was then never recorded.
                if not consumers:
                    return False
                for a in nx.ancestors(second_state._nx, we.src) | {we.src}:
                    if not isinstance(a, nodes.AccessNode) or a.data not in first_out_data:
                        continue
                    if second_state.in_degree(a) != 0:
                        continue  # re-written inside the second state: not a merge point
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
                # Hoisted: depends only on the readers of ``wnode.data``, not on the write edge.
                #  Computed at the point the first write edge needs it, so a writer that needs
                #  none still pays nothing.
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
                        # The anti-dependency is on the READ ITSELF, which happens at the
                        # reader's CONSUMER (the tasklet / map that reads through the access
                        # node), not at the access node (a pure source node has no
                        # computation and is always "ready"). Ordering only the access node
                        # before the write leaves the consumer a free sibling that codegen
                        # may still schedule after the overwrite. So order every consumer of
                        # every first-state reader of ``d`` before the second-state writer.
                        #
                        # When the consumer is a scope ENTRY (the read feeds a Map/Consume),
                        # the ordering endpoint must be the matching EXIT, not the entry: an
                        # edge out of an entry node is *inside* that scope, so it would drag
                        # the whole second-state subgraph into the map scope (scope_dict
                        # recurses through every successor of an EntryNode) -- a silent
                        # miscompile that ``validate()`` does not catch. The exit also orders
                        # the map's internal reads, which is exactly what the WAR needs.
                        if consumers is None:
                            return False
                        if consumers:
                            self.connections_to_make.append(("war", consumers, [wnode]))
                        break

            def war_ordered(writers: list[nodes.AccessNode]) -> bool:
                """Whether a recorded edge orders every one of ``writers`` after the first state's reads of its container:
                the writer's own, or that of an earlier writer of the container it follows in the second state."""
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

            # Apply transformation in case all paths to the second state's
            # nodes go through the same access node, which implies sequential
            # behavior in SDFG semantics.
            first_output_names = {node.data for node in first_output}
            second_input_names = {node.data for node in second_input}

            # If any first output that is an input to the second state
            # appears in more than one CC, fail
            matches = first_output_names & second_input_names
            # One pass over the components instead of one pass per matching name.
            cc_appearances: dict[str, int] = {}
            for cc in first_cc_output:
                for dname in {n.data for n in cc}:
                    cc_appearances[dname] = cc_appearances.get(dname, 0) + 1
            if any(cc_appearances.get(match, 0) > 1 for match in matches):
                return False

            # Recreate fused connected component correspondences, and then
            # check for hazards
            resulting_ccs: list[CCDesc] = StateFusionExtended.find_fused_components(
                first_cc_input, first_cc_output, second_cc_input, second_cc_output
            )

            # Hoisted: the leaf (topological) instance of a name depends only on ``first_state``,
            # but was recomputed for every connected component below. Lazy so a probe that never
            # reaches the loop does not pay for it.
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

            # NOTE: parallel resulting components used to re-ask "does either state hold a Tasklet
            #  with ordered side effects" here. ``state_has_side_effect_node`` above already
            #  refused on exactly that predicate over a superset of the nodes (it also descends
            #  into nested SDFGs), so the answer here was always False. Dropped: it re-parsed
            #  every tasklet's code.

            # Check for data races
            for fused_cc in resulting_ccs:
                # Write-Write hazard - data is output of both first and second
                # states, without a read in between
                write_write_candidates = (fused_cc.first_outputs & fused_cc.second_outputs) - fused_cc.second_inputs

                # Those nodes will be the connection points upon fusion. Both the names and
                #  the second-state candidates are ordered: this is a first-match-wins bind
                #  and `_check_paths()` stops at the first match that has a path, so an
                #  arbitrary order makes the verdict differ between runs.
                cc_matches = sorted(fused_cc.first_outputs & fused_cc.second_inputs)
                # Sorted once per component, not once per matching name.
                cc_second_inputs = (
                    in_state_order(second_state, fused_cc.second_input_nodes, second_order) if cc_matches else []
                )
                match_nodes: dict[nodes.AccessNode, nodes.AccessNode] = {}
                for match in cc_matches:
                    read, *others = [n for n in cc_second_inputs if n.data == match]
                    instance = merged_instance(match, read)
                    # ``fuse`` binds every source read of a container to the instance the first one takes
                    if any(merged_instance(match, other) is not instance for other in others):
                        return False
                    match_nodes[instance] = read

                # If we have potential candidates, check if there is a
                # path from the first write to the second write (in that
                # case, there is no hazard):
                for cand in sorted(write_write_candidates):
                    nodes_first = first_output_by_data.get(cand, [])
                    nodes_second = second_output_by_data.get(cand, [])

                    # If there is a path for the candidate that goes through
                    # the match nodes in both states, there is no conflict
                    if not self._check_paths(
                        first_state, second_state, match_nodes, nodes_first, nodes_second, False, False
                    ):
                        if not self.aggressive_merges:
                            return False
                        # Last writer (second) wins: the first writers it overlaps go before the second's, past the
                        # match nodes
                        overlapping = overlapping_writers(first_state, nodes_first, second_state, nodes_second, facts)
                        self.connections_to_make.append(("read_before", overlapping, nodes_second))
                        continue
                    # A WAR edge onto a match keeps it from merging, and that order with it: an overlap needs its own edge
                    if any(
                        kind == "war" for kind, *_ in self.connections_to_make
                    ) and StateFusionExtended.memlets_intersect(
                        first_state, nodes_first, False, second_state, nodes_second, False, facts
                    ):
                        self.connections_to_make.append(("waw", nodes_first, nodes_second))
                # A second-state read of a first-state output merges with one first-state instance: it orders a
                # first-state writer upstream of that instance before a second-state writer downstream of the read,
                # and no other pair. Refuse when an unordered pair overlaps.
                for cand in sorted((fused_cc.first_outputs & fused_cc.second_outputs) & fused_cc.second_inputs):
                    merged = [(a, b) for a, b in match_nodes.items() if a.data == cand]
                    seconds = [n for n in fused_cc.second_output_nodes if n.data == cand]
                    for w1 in first_output_by_data.get(cand, []):
                        for w2 in seconds:
                            # Every writer into ``w2`` has to follow the read, not one of them (a memset beside a map
                            # writing the other half of the container)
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
                # End of write-write hazard check

                first_inout = fused_cc.first_inputs | fused_cc.first_outputs
                sorted_first_inout = sorted(first_inout)  # Hoisted: was re-sorted per other_cc.
                for other_cc in resulting_ccs:
                    # NOTE: Special handling for `other_cc is fused_cc`
                    if other_cc is fused_cc:
                        # Checking for potential Read-Write data races
                        for d in sorted_first_inout:
                            if d in other_cc.second_outputs:
                                # A node only an empty ordering edge enters writes nothing
                                nodes_second = [
                                    n
                                    for n in second_output_by_data.get(d, [])
                                    if any(not e.data.is_empty() for e in second_state.in_edges(n))
                                ]
                                if not nodes_second:
                                    continue
                                # Read-Write race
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
                                # Read-write hazard where an access node is connected
                                # to more than one output at once: (a) -> (b)  |  (d) -> [code] -> (d)
                                #                                     \-> (c)  |
                                # in the first state, and the same memory is inout in the second state
                                # All paths need to lead to `src`
                                if not war_ordered(nodes_second) and not self._check_all_paths(
                                    first_state, second_state, match_nodes, nodes_first, nodes_second, True, False
                                ):
                                    return False

                                # Same-cc write-after-read (first reads ``d``, second writes
                                # it) is handled uniformly by the consolidated WAR recorder
                                # above: it adds a first-reader -> second-writer happens-before
                                # edge (or exempts it when the write value flows from
                                # first-produced data). No reject here.

                        continue
                    # If an input/output of a connected component in the first
                    # state is an output of another connected component in the
                    # second state, we have a potential data race (Read-Write
                    # or Write-Write)
                    for d in sorted_first_inout:
                        if d in other_cc.second_outputs:
                            # Check for intersection (if None, fusion is ok)
                            nodes_second = second_output_by_data.get(d, [])
                            # Cross-cc write-after-read (first reads ``d``, second writes it)
                            # is handled uniformly by the consolidated WAR recorder above
                            # (first-reader -> second-writer happens-before edge).
                            # Write-Write race (output dependency): both states write ``d``.
                            # Last writer (second) wins. Keep the two writer nodes distinct
                            # and add a happens-before edge first-write -> second-write so a
                            # later reorder cannot flip the last writer.
                            if d in fused_cc.first_outputs:
                                nodes_first = overlapping_writers(
                                    first_state, first_output_by_data.get(d, []), second_state, nodes_second, facts
                                )
                                if nodes_first:
                                    self.connections_to_make.append(("waw", nodes_first, nodes_second))
                    # End of data race check

                # Read-after-write dependencies: if there is an output of the
                # second state that is an input of the first, ensure all paths
                # from the input of the first state lead to the output.
                # Otherwise, there may be a RAW due to topological sort or
                # concurrency.
                second_inout = (fused_cc.first_inputs | fused_cc.first_outputs) & fused_cc.second_outputs
                for inout in sorted(second_inout):
                    nodes_first = [n for n in match_nodes if n.data == inout]
                    read_first = [n for n in nodes_first if first_state.out_degree(n) > 0]
                    if read_first:
                        # The second state rewrites a container the first state writes and then reads. The second
                        # state binds to that same node; its writers are ordered after every first-state read of it.
                        writers = second_output_by_data.get(inout, [])
                        endpoints = ordering_endpoints(read_first) if self.aggressive_merges else None
                        if not endpoints or not writers:
                            return False
                        self.connections_to_make.append(("read_before", endpoints, writers))
                        continue

                    # If we have potential candidates, check if there is a
                    # path from the first read to the second write (in that
                    # case, there is no hazard):
                    nodes_first = in_state_order(
                        first_state,
                        {n for n in fused_cc.first_input_nodes + fused_cc.first_output_nodes if n.data == inout},
                        first_order,
                    )
                    nodes_second = in_state_order(
                        second_state, {n for n in fused_cc.second_output_nodes if n.data == inout}, second_order
                    )

                    # If there is a path for the candidate that goes through
                    # the match nodes in both states, there is no conflict
                    if not self._check_paths(
                        first_state, second_state, match_nodes, nodes_first, nodes_second, True, False
                    ):
                        # A first-state write is ordered by the write-write checks above (an edge or a refusal), a
                        # first-state read (a step's ``vel += acc * dt`` ahead of the next ``acc``) by the recorded
                        # write-after-read edges
                        reads = any(is_read(first_state, n) for n in nodes_first)
                        if not self.aggressive_merges or (reads and not war_ordered(nodes_second)):
                            return False

                # End of read-write hazard check

                # Read-after-write dependencies: if there is more than one first
                # output with the same data, make sure it can be unambiguously
                # connected to the second state
                if len(fused_cc.first_output_nodes) > len(fused_cc.first_outputs):
                    for inpnode in fused_cc.second_input_nodes:
                        found = None
                        for outnode in fused_cc.first_output_nodes:
                            if outnode.data != inpnode.data:
                                continue
                            if StateFusionExtended.memlets_intersect(
                                first_state, [outnode], False, second_state, [inpnode], True, facts
                            ):
                                # If found more than once, either there is a
                                # path from one to another or it is ambiguous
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

            # A happens-before edge that lands on a second-state read keeps it a non-source, which merges only with a
            # first-state instance it intersects; one the first state reaches by ordering edges alone then stays apart,
            # though the WAW checks above order a container both states write through that merge
            # A rewrite fed by a read of its own data is ordered through that read's merge instead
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
        # This will populate `self.connections_to_make`. A False verdict means the recorder stopped
        # early, so that list is INCOMPLETE -- wiring a partial set of happens-before edges drops an
        # ordering (a silent miscompile), so decline instead. Nothing is mutated before this point.
        # Replayed in the mode the MATCH was made in. Hardcoding the strict mode here turned every
        # permissive-only match into a silent no-op -- the driver counts an application either way,
        # so ``apply_transformations_repeated`` re-matched the same pair forever (measured on 31
        # corpus kernels under ``permissive=True``).
        if self.can_be_applied(graph, self.expr_index, sdfg, permissive=self._matched_permissive):
            self.fuse(graph, sdfg)

    def fuse(self, graph: ControlFlowRegion, sdfg) -> None:
        """Fuse the matched states. The caller's ``can_be_applied`` just accepted them on this very graph, so
        ``connections_to_make`` is complete: a driver that probes and fuses in one step skips ``apply``'s replay."""
        first_state: SDFGState = self.first_state
        second_state: SDFGState = self.second_state

        self.fuse_edge(graph, first_state, second_state)
        if self.fuse_empty_state(graph, first_state, second_state):
            return

        # Normal case: both states are not empty

        # Edges that ALREADY break the memlet.data rule before the merge are the caller's, not
        # ours. Snapshot them so the post-apply check fires on damage this merge caused and does
        # not turn a malformed input state into an ``apply`` crash.
        preexisting = {(e.src, e.dst, name) for _, e, _, _, name in mismatched_data_edges(first_state, sdfg)}
        preexisting |= {(e.src, e.dst, name) for _, e, _, _, name in mismatched_data_edges(second_state, sdfg)}

        # Disjoint producers of one container the second state reads become one access node
        for kind, producers, _ in self.connections_to_make:
            if kind != "unify":
                continue
            keep = producers[0]
            for other in producers[1:]:
                sdutil.change_edge_dest(first_state, other, keep)
                first_state.remove_node(other)

        top2 = top_level_nodes(second_state)

        # NOTE: We exclude Views from the process of merging common data nodes because it may lead to double edges.
        # The lookup only asks "is this a View", and a descriptor that is gone is not one.
        second_mid = [
            x
            for x in list(nx.topological_sort(second_state._nx))
            if isinstance(x, nodes.AccessNode)
            and second_state.out_degree(x) > 0
            and not isinstance(sdfg.arrays.get(x.data), dt.View)
        ]

        # Merge second state to first state
        # First keep a backup of the topological sorted order of the nodes
        sdict = first_state.scope_dict()
        order = [
            x
            for x in reversed(list(nx.topological_sort(first_state._nx)))
            if isinstance(x, nodes.AccessNode) and sdict[x] is None
        ]
        # A seeded accumulation is ordered by its ``seed`` entry; its WAW edges land on second-state source
        # AccessNodes that may later merge upstream of the seed and close a cycle (ludcmp ``w``).
        seeded = {n for kind, _, second_nodes in self.connections_to_make if kind == "seed" for n in second_nodes}
        second_sources = [n for n in top2 if second_state.in_degree(n) == 0]
        for node in second_state.nodes():
            if isinstance(node, nodes.NestedSDFG):
                # update parent information
                node.sdfg.parent = first_state

            # The node could have been added when adding connections by add_nedge hence the need to check
            if node not in first_state._nodes:
                first_state.add_node(node)

        # Adds every node before wiring hazards; a token pair needs both endpoints in the state.
        for node in second_state.nodes():
            # Wire the happens-before edges ``can_be_applied`` recorded for the false
            # dependencies -- WAW (first-write -> second-write) and WAR (first-read ->
            # second-write). The edge lands on the second-state SOURCE ``i`` that leads to
            # the hazard node, so the first-state endpoint is ordered before the whole
            # second-state chain producing / overwriting the datum. (RAW, a TRUE data
            # dependency, is handled by the common-data-node merge below, not here.)
            for kind, first_nodes, second_nodes in self.connections_to_make:
                if kind == "waw" and node in seeded:
                    continue
                if node in second_nodes:
                    for i in second_sources:
                        if kind in ("seed", "read_before") and isinstance(i, nodes.AccessNode):
                            # A source AccessNode may merge into a first-state node upstream of the seed
                            # writer, closing a cycle (ludcmp ``w = y[i]; w(+)= ...``); its consumers never merge.
                            # A library node takes no ordering edge (it counts its inputs); it is ordered through ``i``.
                            for j in first_nodes:
                                for k in dict.fromkeys(e.dst for e in second_state.out_edges(i)):
                                    if j not in first_state._nodes or not nx.has_path(second_state._nx, k, node):
                                        continue
                                    target = i if isinstance(k, nodes.LibraryNode) else k
                                    if not first_state.edges_between(j, target):
                                        first_state.add_order(j, target)
                            continue
                        # Plain reachability. (Do NOT use ``all_nodes_between``: it returns an
                        # EMPTY SET -- not None -- as soon as its DFS hits any sink that is not
                        # ``node``, so a second-state source that fans out to another chain made
                        # the guard False and the ordering edge was silently never wired. That
                        # is the most common topology there is, which left both WAR and WAW
                        # connections unhonoured.)
                        if i is not node and not nx.has_path(second_state._nx, i, node):
                            continue
                        # A source read that feeds a Reduce on the way: the Reduce counts data inputs only, so the
                        # order lands on it and the read stays plain (InlineSDFG refuses an ordered read from a map
                        # entry beside a library node: a seeded ``s = 5; s += a[i, :]`` body stayed nested)
                        targets = [i]
                        if i is not node and isinstance(i, nodes.AccessNode):
                            from dace.libraries.standard.nodes.reduce import Reduce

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

        # Merge common (data) nodes
        facts = self.state_facts(first_state)
        merged_nodes = set()
        # Per container, the nodes that took a first-state instance: a later second-state reader finds that instance
        # gone from the candidates and is ordered behind them instead (seeds 349, 1663)
        absorbed: dict[str, list[nodes.AccessNode]] = {}
        # Per container, the first-state instance its first second-state source read merged with
        bound: dict[str, nodes.AccessNode] = {}
        second_writes = {n.data for n in second_state.data_nodes() if is_written(second_state, n)}
        for node in second_mid:
            # merge only top level nodes, skip everything else
            if node not in top2:
                continue

            # ``order`` / ``top`` are snapshots taken before the merges below, so a candidate they
            # still list may already have been removed. Ask the graph (O(1) dict lookup): querying
            # a removed node raises KeyError.
            candidates = [
                x
                for x in order
                if x.data == node.data and x in top and x not in merged_nodes and x in first_state._nodes
            ]
            source_node = first_state.in_degree(node) == 0

            # If not source node, try to connect every memlet-intersecting candidate
            # A second-state read that only ordering edges keep from being a source, here or in its own state
            held_read = not source_node and all(e.data.is_empty() for e in second_state.in_edges(node))
            if held_read and node.data in bound and not nx.has_path(first_state._nx, bound[node.data], node):
                # Every source read of one container reads its value at the state boundary: the instance a sibling read
                # already took, also when this one is held behind an ordering edge; one its holder follows would close a
                # cycle, and the read is ordered behind it below instead
                n = bound[node.data]
                sdutil.change_edge_src(first_state, node, n)
                sdutil.change_edge_dest(first_state, node, n)
                first_state.remove_node(node)
                continue
            if not source_node:
                # WAW guard: refuse the same-name merge when ``can_be_applied``
                # flagged a write-write hazard for this (cand, node) data via
                # ``connections_to_make`` (cross-CC sibling writes that need
                # happens-before ordering, not last-writer-wins collapse). The
                # empty memlet added above wires the ordering; leaving both
                # AccessNodes distinct is what preserves correctness when the two
                # chains write different source data to the same shared scalar.
                # Pinned by compound_nest's per-iteration ``arr_index`` (TSVC-
                # shape sibling tasklets where both writers feed disjoint ``arr``
                # subsets).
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
                        # Record the merged-away node so a later ``second_mid`` node with the same
                        # data does not re-select it: ``candidates`` (above) filters on the stale
                        # ``order`` / ``top`` snapshots, which still contain this now-removed node.
                        # Without this, ``memlets_intersect`` re-queries ``first_state.in_edges(cand)``
                        # on a deleted node -> ``KeyError`` (cloudsc gpu_scc's many same-named
                        # ``__t0_split_*`` from SplitTasklets). Mirrors the ``merged_nodes.add(n)``
                        # in the general same-name-merge branch below.
                        merged_nodes.add(cand)
                if took:
                    absorbed.setdefault(node.data, []).append(node)
                    if held_read:
                        # The held read now stands for the value at the state boundary: its sibling reads bind to it
                        bound.setdefault(node.data, node)
                elif second_state.out_degree(node) > 0:
                    # An unmerged read of a container the second state rewrites stays behind the first-state writers
                    # that rewrite or the read overlaps: the WAW check counted on the merge to order them, and orders
                    # only the writers the rewrite overlaps
                    rewrites = [
                        n for n in second_state.data_nodes() if n.data == node.data and is_written(second_state, n)
                    ]
                    # A source in its own state stopped being a source through an ordering edge alone, and so missed the
                    # merge with the last instance not ahead of it, which the check counted on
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
                # Every source read of one container reads its value at the state boundary: the instance the first took
                n = bound[node.data]
            elif len(candidates) == 0:
                continue
            elif node.data in second_writes:
                # When the second state also writes the container, the WAW check orders the first state's writers
                # through the topologically last instance, so the read has to merge with that one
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

        # Technically unneeded, but better to keep track.
        self.connections_to_make.clear()

        # Post-apply structural check: never let a buggy merge leave an
        # invalid SDFG behind. Always run the cheap focused check; the
        # ``strict_validate`` knob additionally runs full ``sdfg.validate()``
        # for paranoid debug runs. Pinned by the s118-class regression where
        # the merger left an edge whose ``memlet.data`` referenced a node
        # that was no longer in the fused state's data flow.
        self._post_apply_check(first_state, preexisting)

    def _post_apply_check(self, fused_state: SDFGState, preexisting) -> None:
        """Cheap structural validation focused on the failure modes the
        merger historically produced: a cyclic fused state, and an edge whose
        ``memlet.data`` names neither memlet-path endpoint.

        :param preexisting: ``(src, dst, memlet.data)`` triples that already broke the
                            data rule in the two input states. Those are the caller's
                            damage, not the merge's, and must not raise.
        :raises InvalidSDFGEdgeError: when an offending edge is found.
        """
        ssdfg = fused_state.sdfg
        state_id = ssdfg.node_id(fused_state) if fused_state in ssdfg.nodes() else 0

        # Acyclicity net: the WAR/WAW happens-before edges all point first-state ->
        # second-state and RAW merges are guarded against creating a path cycle, so the
        # fused state must stay a DAG. A cyclic state is unschedulable; fail loud here
        # rather than emit a silently reordered kernel. Cheap: one DAG test.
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
