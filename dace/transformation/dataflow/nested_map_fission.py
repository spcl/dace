# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``NestedMapFission`` — duplicate a parent map around each inner child.

Single-state transformation applied at a top-level ``MapEntry``. The
base match requires:

- The ``MapEntry``'s body contains exactly one ``NestedSDFG``.
- That ``NestedSDFG`` is exactly one state, with no control flow around it.
- That state has K >= 2 top-level children -- either ``MapEntry`` nodes
  or ``Tasklet`` nodes outside any map scope.

Apply fissions the parent map into K copies, each wrapping a pruned
``NestedSDFG`` that retains exactly one child's subgraph. Top-level
``Tasklet`` children are first wrapped in a single-iteration trivial map
so every sibling is a ``MapEntry``; this preserves perfect-nesting shape
in the output.

Outer-state edges are re-routed: each duplicate receives only the inputs
its child reads and only the outputs its child writes. Arrays no longer
referenced inside a duplicate's pruned state are dropped from that
``NestedSDFG`` so validation's non-transient-as-connector requirement
holds.

Design — generalization to imperfectly-nested parent bodies
-----------------------------------------------------------

The base match required the parent ``MapEntry``'s body to be *exactly*
the single ``NestedSDFG`` plus the ``AccessNode`` s wired through the
parent ``MapEntry`` / ``MapExit``. Real Python-frontend output for an
imperfect nest (a statement *between* the outer ``dace.map`` and the
inner loop, e.g. ``for j: s = f(j); for i: x[i, j] = s``) instead emits
the parent body as an *intervening* chain of ``Tasklet`` / transient
``AccessNode`` nodes feeding a ``NestedSDFG`` input connector. The base
``apply`` deleted every such body node without replicating it, silently
dropping the intervening computation (or failing validation).

This pass generalizes the match to admit an intervening chain of the
shape ``parent MapEntry -> (Tasklet | transient AccessNode)+ -> NestedSDFG
input connector`` and *sinks* the whole chain into the ``NestedSDFG``'s
single inner state once, before fission. After sinking, the chain's final
``AccessNode`` is an ordinary inner producer that the existing K-way
fission already replicates per child (the very same shared-producer path
exercised by the velocity ``cfl_clipping`` pattern). No outer-state edge
surgery is therefore required, and the proven duplication machinery is
fully reused.

Design — cross-child ordering
-----------------------------

Fission replays the parent iteration space once per child, so two children
that touch the same container must keep their original relative order. The
children are ordered by ``dfs_topological_sort`` -- the very traversal
codegen uses to emit a state -- and every ordered pair with a RAW / WAR /
WAW conflict gets an empty (dependency) memlet from the earlier duplicate's
``MapExit`` to the later duplicate's ``MapEntry``. That is DaCe's standard
happens-before encoding, and it constrains codegen's topological traversal
without adding data movement. Only conflicting pairs are linked, so
independent children stay free to be scheduled in any order.

Ordering alone is not sufficient: the conflicting value must also be able to
*cross* the duplicate boundary. Each duplicate wraps its own pruned
``NestedSDFG``, so a container that is an inner transient in the original
``NestedSDFG`` is a distinct allocation in every copy and the value cannot
flow. Such a conflict is rejected outright; a conflict on a container that
is already a ``NestedSDFG`` connector travels through the shared outer array
and only needs the ordering edge.

Soundness. A chain is admitted only when every chain node is a
side-effect-free, deterministic dataflow node (a ``Tasklet`` or a
*transient* ``AccessNode``), no carried memlet uses write-conflict
resolution (``wcr``), the chain reads no array data through the parent
``MapEntry`` (only the parent map's iteration symbols / free symbols /
constants -- already available inside the ``NestedSDFG`` via its
``symbol_mapping``), and the chain's result is observed only by the
``NestedSDFG``. Under these conditions, evaluating the chain once per
fissioned parent yields bit-identical results to evaluating it once and
fanning it out, because the duplicated parent map replays the identical
iteration space and every chain node is a pure function of the parent
map's symbols. Any body that violates the conditions is rejected, so
forcing perfect nesting can never change results. Bare two-level perfect
nests (no intervening nodes) keep their original fast path unchanged.
"""

import copy as _copy

from ordered_set import OrderedSet

from dace import memlet as mm
from dace import nodes, properties
from dace.optionals import required
from dace.sdfg import SDFG, SDFGState
from dace.sdfg import utils as sdutil
from dace.transformation import transformation as xf
from dace.transformation.dataflow.map_fission import MapFission

#: Node types admitted in a replicable intervening chain in an imperfectly
#: nested parent-map body (side-effect-free, deterministic dataflow).
REPLICABLE_INTERVENING_TYPES = (nodes.Tasklet, nodes.AccessNode)


@properties.make_properties
class NestedMapFission(xf.SingleStateTransformation):
    """Duplicate a parent map so each inner map gets its own wrapper."""

    parent_entry = xf.PatternNode(nodes.MapEntry)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.parent_entry)]

    def can_be_applied(self, graph: SDFGState, expr_index, sdfg: SDFG, permissive=False) -> bool:
        pe = self.parent_entry
        px = graph.exit_node(pe)
        # One scope map for the whole scan: `entry_node()` copies it per node, so this is O(N^2).
        scope = graph.scope_dict()
        body = [n for n in graph.nodes() if scope[n] is pe]
        nsdfgs = [n for n in body if isinstance(n, nodes.NestedSDFG)]

        # A buffer sized by the parent map's parameter is one slice per iteration of that map: copies of the map
        # cannot widen it, because the parameter is undefined where the widened buffer lives.
        params = set(pe.map.params)
        if any(
            any(str(s) in params for s in sdfg.arrays[n.data].free_symbols)
            for n in graph.scope_subgraph(pe).data_nodes()
        ):
            return False

        # Inlined same-state form (no NestedSDFG indirection): a parent map --
        # at any nesting depth -- directly encloses two or more inner maps.
        # Duplicating the parent per independent inner map while respecting
        # data dependencies is exactly ``MapFission`` (its no-NestedSDFG
        # expression); delegate to that proven, dependency-aware logic.
        # Applied repeatedly this cascades an arbitrarily deep nest, e.g.
        # ``m1[m2[m3; m4]]`` into ``m1[m2[m3]]`` and ``m1[m2[m4]]``.
        if len(nsdfgs) == 0:
            inner = [n for n in body if isinstance(n, nodes.MapEntry)]
            if len(inner) < 2:
                return False
            # A per-iteration value one inner map computes for another (an argmax's row maximum) stays in one copy:
            # fission would store it to a buffer over the parent map between the copies
            exits = {graph.exit_node(m) for m in inner}
            for node in body:
                if not isinstance(node, nodes.AccessNode) or not sdfg.arrays[node.data].transient:
                    continue
                if any(e.src in exits for e in graph.in_edges(node)) and any(
                    e.dst in inner for e in graph.out_edges(node)
                ):
                    return False
            return MapFission.can_be_applied_to(sdfg, map_entry=pe)

        # NestedSDFG-wrapped path (original behavior): only at the top level.
        if scope[pe] is not None:
            return False
        if len(nsdfgs) != 1:
            return False
        nsdfg = nsdfgs[0]
        inner = nsdfg.sdfg
        # The copies hold one state each: a loop or branch around the body would be dropped with it
        if len(inner.nodes()) != 1 or not isinstance(inner.nodes()[0], SDFGState):
            return False

        # Every body node other than the single NestedSDFG and the AccessNodes
        # wired directly through the parent MapEntry/MapExit (the base
        # perfect-nest shape) must form a replicable intervening chain.
        if not _intervening_chain_is_replicable(graph, pe, px, nsdfg, body):
            return False

        inner_state = list(inner.states())[0]
        top_children = _ordered_top_children(inner_state)
        if len(top_children) < 2:
            return False
        # A library node or nested SDFG at the top level belongs to no child: no copy would keep it
        inner_scope = inner_state.scope_dict()
        if any(
            isinstance(n, (nodes.LibraryNode, nodes.NestedSDFG)) and inner_scope[n] is None for n in inner_state.nodes()
        ):
            return False
        # Likewise a top-level copy that no single child keeps both ends of (ICON velocity_tendencies'
        # ``z_vt_ie(:, 1) = vt(:, 1)`` beside two tasklets): every copy would drop it
        kept = [child_subgraph(inner_state, c) for c in top_children]
        if any(
            inner_scope[e.src] is None and not any(e.src in k and e.dst in k for k in kept) for e in inner_state.edges()
        ):
            return False
        # Each child becomes its own parent-map copy. Cross-child dependencies
        # survive only when the shared container crosses the NestedSDFG
        # boundary; ``apply`` then restores their original order with an
        # explicit happens-before edge per conflicting pair.
        conflicts = _cross_child_conflicts(inner_state, top_children)
        return not conflicts or _conflicts_are_materializable(inner_state, top_children, nsdfg, conflicts)

    def apply(self, graph: SDFGState, sdfg: SDFG):
        pe = self.parent_entry
        px = graph.exit_node(pe)
        scope = graph.scope_dict()
        body = [n for n in graph.nodes() if scope[n] is pe]

        # Inlined same-state form: delegate to MapFission (see can_be_applied).
        if not any(isinstance(n, nodes.NestedSDFG) for n in body):
            MapFission.apply_to(sdfg, map_entry=pe, verify=False, save=False, annotate=False)
            return

        orig_nsdfg = next(n for n in body if isinstance(n, nodes.NestedSDFG))
        inner_state = list(orig_nsdfg.sdfg.states())[0]

        # Imperfect-nest generalization: sink any intervening chain into the
        # NestedSDFG's only state so the existing fission path replicates it.
        sunk = _sink_intervening_chain(graph, pe, orig_nsdfg, body)

        # Bare top-level Tasklets become siblings via a trivial map, except
        # sunk-chain producers, which are replicated per child by
        # ``child_subgraph`` and must not turn into independent siblings.
        for n in list(inner_state.nodes()):
            if isinstance(n, nodes.Tasklet) and inner_state.entry_node(n) is None and n not in sunk:
                _wrap_tasklet_in_trivial_map(inner_state, n)

        child_entries = _ordered_top_children(inner_state, (nodes.MapEntry,))
        outer_in_by, outer_out_by = _outer_plumbing(graph, pe, px, orig_nsdfg)

        duplicates = []
        for ch_entry in child_entries:
            keep = child_subgraph(inner_state, ch_entry)
            duplicates.append(_build_duplicate(graph, pe, px, orig_nsdfg, inner_state, keep, outer_in_by, outer_out_by))

        # Restore the original intra-state order across the duplicates: an
        # empty memlet is DaCe's happens-before edge and carries no data.
        for i, j in _cross_child_conflicts(inner_state, child_entries):
            graph.add_nedge(duplicates[i][1], duplicates[j][0], mm.Memlet())

        # Each duplicate is wired only to the outer access nodes its own child reads or writes, so
        # one that no child uses keeps no edge once the original scope goes -- and an isolated node
        # is not a valid SDFG (tsvc_2_5 fission_dep_const_offset).
        outer_touched: OrderedSet[nodes.Node] = OrderedSet(e.src for e in graph.in_edges(pe))
        outer_touched.update(e.dst for e in graph.out_edges(px))
        for ie in list(graph.in_edges(pe)):
            graph.remove_edge(ie)
        for oe in list(graph.out_edges(px)):
            graph.remove_edge(oe)
        scope = graph.scope_dict()  # Re-read: the edge removals above invalidated the old one.
        body = [n for n in graph.nodes() if scope[n] is pe]
        for n in body + [pe, px]:
            if n in graph.nodes():
                graph.remove_node(n)
        for n in outer_touched:
            if n in graph.nodes() and graph.in_degree(n) == 0 and graph.out_degree(n) == 0:
                graph.remove_node(n)


def _direct_io_access_nodes(graph: SDFGState, pe: nodes.MapEntry, px: nodes.MapExit) -> set[nodes.Node]:
    """``AccessNode`` s wired directly to the parent ``MapEntry`` outputs or
    ``MapExit`` inputs (the base perfect-nest plumbing).

    :param graph: The state containing the parent map scope.
    :param pe: The parent ``MapEntry``.
    :param px: The parent ``MapExit``.
    :returns: The set of directly-wired ``AccessNode`` s.
    """
    direct: set[nodes.Node] = set()
    # An empty memlet only orders a map-local access node after the entry or before the exit: no plumbing
    for e in graph.out_edges(pe):
        if isinstance(e.dst, nodes.AccessNode) and not e.data.is_empty():
            direct.add(e.dst)
    for e in graph.in_edges(px):
        if isinstance(e.src, nodes.AccessNode) and not e.data.is_empty():
            direct.add(e.src)
    return direct


def _child_data_io(state: SDFGState, child: nodes.Node) -> tuple[set[str], set[str]]:
    """The data containers read and written across one top-level child's scope
    boundary (a child ``MapEntry`` and its body, or a bare ``Tasklet``).

    :param state: The inner state holding the child.
    :param child: A top-level ``MapEntry`` or ``Tasklet``.
    :returns: ``(reads, writes)`` data-container name sets.
    """
    if isinstance(child, nodes.MapEntry):
        cx = state.exit_node(child)
        scope = set(state.all_nodes_between(child, required(cx))) | {child, cx}
    else:
        scope = {child}
    reads: set[str] = set()
    writes: set[str] = set()
    operands: set[nodes.Node] = set()
    results: set[nodes.Node] = set()
    for e in state.edges():
        if e.data is None or e.data.data is None:
            continue
        if e.dst in scope and e.src not in scope:
            reads.add(e.data.data)
            operands.add(e.src)
        if e.src in scope and e.dst not in scope:
            writes.add(e.data.data)
            results.add(e.dst)
    # The copies an operand arrives through and a result leaves through belong to the child, since
    # fission keeps them in its duplicate (``child_subgraph``): the container they end at is the
    # one the child really reads or writes.
    reads.update(n.data for n in _copy_chain(state, operands, downstream=False))
    writes.update(n.data for n in _copy_chain(state, results, downstream=True))
    return reads, writes


def _copy_chain(state: SDFGState, starts, downstream: bool) -> set[nodes.AccessNode]:
    """The top-level ``AccessNode`` s reached from ``starts`` through ``AccessNode``-to-``AccessNode``
    copies, following the data forward (``downstream``) or back to where it came from.

    :param state: The inner state to walk.
    :param starts: The nodes to walk from; only ``AccessNode`` s continue the walk.
    :param downstream: Follow out-edges when ``True``, in-edges otherwise.
    :returns: The reached ``AccessNode`` s, ``starts`` excluded.
    """
    scope = state.scope_dict()
    reached: set[nodes.AccessNode] = set()
    frontier = [n for n in starts if isinstance(n, nodes.AccessNode)]
    while frontier:
        node = frontier.pop()
        edges = state.out_edges(node) if downstream else state.in_edges(node)
        for e in edges:
            other = e.dst if downstream else e.src
            if isinstance(other, nodes.AccessNode) and scope[other] is None and other not in reached:
                reached.add(other)
                frontier.append(other)
    return reached


def _ordered_top_children(state: SDFGState, types=(nodes.MapEntry, nodes.Tasklet)) -> list[nodes.Node]:
    """The state's top-level children, in the order codegen would emit them.

    ``dfs_topological_sort`` is the same traversal the code generator's
    dispatcher uses to walk a state, so this ordering is exactly the original
    intra-state execution order that fission must preserve.

    :param state: The inner state to scan.
    :param types: Node types admitted as children.
    :returns: The matching top-level nodes in topological order.
    """
    rank = {n: i for i, n in enumerate(sdutil.dfs_topological_sort(state))}
    scope = state.scope_dict()
    children = [n for n in state.nodes() if scope[n] is None and isinstance(n, types)]
    return sorted(children, key=lambda n: rank.get(n, len(rank)))


def _cross_child_conflicts(state: SDFGState, children: list[nodes.Node]) -> list[tuple[int, int]]:
    """Ordered child index pairs whose data accesses conflict.

    A pair ``(i, j)`` with ``i`` before ``j`` conflicts on a container when
    ``i`` writes it and ``j`` reads or writes it (RAW / WAW), or ``i`` reads it
    and ``j`` writes it (WAR). Writers of every child type are considered --
    a bare ``Tasklet`` child writes just as a child map does -- and a container
    being a ``NestedSDFG`` connector is no evidence of independence: it is
    precisely a shared container that both children touch.

    :param state: The inner state holding the children.
    :param children: Top-level children in execution order.
    :returns: Conflicting ``(earlier_index, later_index)`` pairs.
    """
    io = [_child_data_io(state, c) for c in children]
    conflicts: list[tuple[int, int]] = []
    for i in range(len(children)):
        reads_i, writes_i = io[i]
        for j in range(i + 1, len(children)):
            reads_j, writes_j = io[j]
            if (writes_i & (reads_j | writes_j)) or (reads_i & writes_j):
                conflicts.append((i, j))
    return conflicts


def _conflicts_are_materializable(
    state: SDFGState, children: list[nodes.Node], nsdfg: nodes.NestedSDFG, conflicts: list[tuple[int, int]]
) -> bool:
    """Whether every conflicting value can cross the duplicate boundary.

    Each duplicate wraps its own pruned ``NestedSDFG``, so a container that is
    an inner transient exists once per copy and a value written in one copy can
    never be observed in another -- ordering cannot repair that. A container
    that is already a ``NestedSDFG`` connector is backed by the shared outer
    array, so the value does travel and an ordering edge is enough.

    :param state: The inner state holding the children.
    :param children: Top-level children in execution order.
    :param nsdfg: The NestedSDFG whose connectors survive the split.
    :param conflicts: Conflicting child index pairs.
    :returns: ``True`` if every conflicting container is a ``NestedSDFG``
        connector on each side that needs it.
    """
    io = [_child_data_io(state, c) for c in children]
    for i, j in conflicts:
        reads_i, writes_i = io[i]
        reads_j, writes_j = io[j]
        for name in (writes_i & (reads_j | writes_j)) | (reads_i & writes_j):
            for reads, writes in ((reads_i, writes_i), (reads_j, writes_j)):
                if name in writes and name not in nsdfg.out_connectors:
                    return False
                if name in reads and name not in nsdfg.in_connectors:
                    return False
    return True


def _intervening_chain(
    graph: SDFGState, pe: nodes.MapEntry, px: nodes.MapExit, nsdfg: nodes.NestedSDFG, body: list[nodes.Node]
) -> list[nodes.Node]:
    """Return the body nodes that form the intervening chain (everything that
    is neither the ``NestedSDFG`` nor a directly-wired ``AccessNode``).

    :param graph: The state containing the parent map scope.
    :param pe: The parent ``MapEntry``.
    :param px: The parent ``MapExit``.
    :param nsdfg: The single ``NestedSDFG`` in the parent body.
    :param body: All nodes scoped directly under ``pe``.
    :returns: The intervening nodes (unordered, may be empty).
    """
    direct = _direct_io_access_nodes(graph, pe, px)
    # ``body`` (nodes whose enclosing scope is ``pe``) includes the parent
    # ``MapExit`` itself; it is the scope boundary, not intervening
    # computation, so exclude it -- otherwise a bare perfect nest (whose only
    # body content is the ``NestedSDFG``) gets a non-empty chain containing the
    # ``MapExit`` and is wrongly rejected as a non-replicable chain.
    return [n for n in body if n is not nsdfg and n is not px and n not in direct]


def _intervening_chain_is_replicable(
    graph: SDFGState, pe: nodes.MapEntry, px: nodes.MapExit, nsdfg: nodes.NestedSDFG, body: list[nodes.Node]
) -> bool:
    """Validate that the intervening chain may be soundly sunk into the
    ``NestedSDFG`` and replicated per fissioned duplicate.

    See the module docstring for the full soundness argument.

    :param graph: The state containing the parent map scope.
    :param pe: The parent ``MapEntry``.
    :param px: The parent ``MapExit``.
    :param nsdfg: The single ``NestedSDFG`` in the parent body.
    :param body: All nodes scoped directly under ``pe``.
    :returns: ``True`` if the chain (possibly empty) is replicable.
    """
    chain = _intervening_chain(graph, pe, px, nsdfg, body)
    if not chain:
        return True  # Base perfect-nest fast path.

    # Conservative supported shape (the canonical frontend imperfect-nest
    # emission): for every fed connector, exactly one producing ``Tasklet``
    # whose only inputs are parent-map symbols, optionally followed by a
    # single transient ``AccessNode``, then the ``NestedSDFG`` input. This
    # keeps the sink a pure data-name remap with no intermediate transients.
    if len(chain) > 2:
        return False
    chain_set = set(chain)
    tasklets = [n for n in chain if isinstance(n, nodes.Tasklet)]
    accesses = [n for n in chain if isinstance(n, nodes.AccessNode)]
    if len(tasklets) != 1 or len(accesses) != len(chain) - 1:
        return False
    t = tasklets[0]

    for n in chain:
        if not isinstance(n, REPLICABLE_INTERVENING_TYPES):
            return False
        if isinstance(n, nodes.AccessNode):
            desc = graph.sdfg.arrays.get(n.data)
            if desc is None or not desc.transient:
                return False
        for ie in graph.in_edges(n):
            if ie.data is not None and ie.data.wcr is not None:
                return False
            # Chain inputs may only be parent-map symbols (an empty dependency
            # edge with no data and no destination connector) or another chain
            # node; no array data may be read through the parent MapEntry.
            if ie.src is pe:
                if ie.dst_conn is not None or (ie.data is not None and ie.data.data is not None):
                    return False
            elif ie.src not in chain_set:
                return False
        for oe in graph.out_edges(n):
            if oe.data is not None and oe.data.wcr is not None:
                return False
            # The chain result must be observed only by the NestedSDFG or by
            # another chain node -- never by the parent MapExit or elsewhere.
            if not (oe.dst is nsdfg or oe.dst in chain_set):
                return False

    # The Tasklet must produce exactly the value(s) consumed by the
    # NestedSDFG, and the chain must terminate at NestedSDFG *input*
    # connectors only.
    feeds_nsdfg = False
    for n in chain:
        for oe in graph.out_edges(n):
            if oe.dst is nsdfg:
                if oe.dst_conn is None:
                    return False
                feeds_nsdfg = True
    return feeds_nsdfg and t is not None


def _sink_intervening_chain(
    graph: SDFGState, pe: nodes.MapEntry, nsdfg: nodes.NestedSDFG, body: list[nodes.Node]
) -> set[nodes.Node]:
    """Move the intervening chain from the parent scope into the
    ``NestedSDFG``'s single inner state.

    After this, the chain's terminal transient ``AccessNode`` (the value the
    inner maps consume through what used to be a ``NestedSDFG`` input
    connector) is produced *inside* the inner state, so the subsequent K-way
    fission replicates it per child via the existing shared-producer path.
    The vacated ``NestedSDFG`` input connectors are removed and the inner
    arrays they backed are marked transient.

    :param graph: The state containing the parent map scope.
    :param pe: The parent ``MapEntry``.
    :param nsdfg: The single ``NestedSDFG`` in the parent body.
    :param body: All nodes scoped directly under ``pe``.
    :returns: The set of clone nodes inserted into the inner state (empty if
        there was no intervening chain).
    """
    px = graph.exit_node(pe)
    chain = _intervening_chain(graph, pe, px, nsdfg, body)
    if not chain:
        return set()
    inner = nsdfg.sdfg
    inner_state = list(inner.states())[0]

    # Validated supported shape: a single producing Tasklet, then (optionally)
    # one transient AccessNode, then the NestedSDFG input connector(s). Clone
    # only the Tasklet; the terminal AccessNode is *absorbed* -- its inner role
    # is already served by the readers of the vacated connector's array.
    t = next(n for n in chain if isinstance(n, nodes.Tasklet))
    inner_t = _copy.deepcopy(t)
    inner_state.add_node(inner_t)

    # Map each fed NestedSDFG-input connector to the Tasklet out-connector
    # whose value reaches it (directly or via the absorbed AccessNode).
    chain_set = set(chain)
    conn_to_srcconn: dict[str, str] = {}
    for e in graph.out_edges(t):
        if e.dst is nsdfg and e.dst_conn is not None:
            conn_to_srcconn[e.dst_conn] = e.src_conn
        elif e.dst in chain_set and isinstance(e.dst, nodes.AccessNode):
            for ee in graph.out_edges(e.dst):
                if ee.dst is nsdfg and ee.dst_conn is not None:
                    conn_to_srcconn[ee.dst_conn] = e.src_conn

    # Wire the cloned Tasklet to every inner reader of each vacated connector's
    # array (one reader per consuming inner map); each reader must gain the
    # producer edge or it would read uninitialized data. The memlet references
    # the inner array (the connector name), not the outer transient.
    for conn, src_conn in conn_to_srcconn.items():
        readers = [
            a
            for a in inner_state.nodes()
            if isinstance(a, nodes.AccessNode) and a.data == conn and inner_state.in_degree(a) == 0
        ]
        if not readers:
            readers = [inner_state.add_access(conn)]
        for consumer in readers:
            inner_state.add_edge(inner_t, src_conn, consumer, None, mm.Memlet.from_array(conn, inner.arrays[conn]))

    # Drop the now-internally-produced input connectors and their outer edges,
    # and make the inner arrays they backed transient (no longer fed from
    # outside the NestedSDFG).
    for conn in conn_to_srcconn:
        for ie in list(graph.in_edges(nsdfg)):
            if ie.dst_conn == conn:
                graph.remove_edge(ie)
        if conn in nsdfg.in_connectors:
            nsdfg.remove_in_connector(conn)
        desc = inner.arrays.get(conn)
        if desc is not None and not desc.transient and conn not in nsdfg.out_connectors:
            desc.transient = True

    # Remove the now-sunk chain nodes (and their dangling parent-scope edges).
    for n in chain:
        for e in list(graph.in_edges(n)) + list(graph.out_edges(n)):
            graph.remove_edge(e)
    for n in chain:
        if n in graph.nodes():
            graph.remove_node(n)

    return {inner_t}


def _copy_state_contents(src: SDFGState, dst: SDFGState) -> dict[nodes.Node, nodes.Node]:
    """Deep-copy all nodes and edges from ``src`` into ``dst``."""
    nmap: dict[nodes.Node, nodes.Node] = {}
    # One memo for the whole clone: a scope's entry and exit share a single Map/Consume object,
    # and a per-node deepcopy hands them one copy each -- an identity split that validate_state
    # now rejects and that CPU codegen would otherwise turn into an unbalanced map brace.
    memo = {}
    for n in src.nodes():
        new_n = _copy.deepcopy(n, memo)
        dst.add_node(new_n)
        nmap[n] = new_n
    for e in src.edges():
        dst.add_edge(nmap[e.src], e.src_conn, nmap[e.dst], e.dst_conn, _copy.deepcopy(e.data))
    return nmap


def child_subgraph(inner_state: SDFGState, ch_entry: nodes.MapEntry | nodes.Tasklet) -> set[nodes.Node]:
    """Subgraph belonging to one child map (or a bare Tasklet not yet wrapped
    in its trivial map): its MapEntry, MapExit, every node scoped under the
    MapEntry, the top-level AccessNodes directly connected to the entry's in-edges or exit's out-edges, the copies those
    output AccessNodes flow on through, and -- for an imperfect nest -- the
    transitive top-level producer chain of any such input AccessNode (the
    sunk intervening chain)."""
    ch_exit = inner_state.exit_node(ch_entry) if isinstance(ch_entry, nodes.MapEntry) else ch_entry
    scope = inner_state.scope_dict()  # Nothing below mutates `inner_state`.
    keep: set[nodes.Node] = {ch_entry, ch_exit}
    keep.update(n for n in inner_state.nodes() if scope[n] is ch_entry)
    frontier: list[nodes.Node] = []
    for e in inner_state.in_edges(ch_entry):
        if isinstance(e.src, nodes.AccessNode):
            keep.add(e.src)
            frontier.append(e.src)
    for e in inner_state.out_edges(ch_exit):
        if isinstance(e.dst, nodes.AccessNode):
            keep.add(e.dst)
    # A result that reaches its container through a copy (``tasklet -> transient -> hc``, npbench
    # cegterg's ``hc[i, j] = np.conj(hc[j, i])``) takes the copy along: without it the duplicate
    # computes the transient and never writes the container.
    keep.update(_copy_chain(inner_state, [e.dst for e in inner_state.out_edges(ch_exit)], downstream=True))
    # Pull in the producer chain feeding kept top-level input AccessNodes so
    # the sunk intervening computation travels into every duplicate.
    while frontier:
        node = frontier.pop()
        for ie in inner_state.in_edges(node):
            src = ie.src
            if src in keep or scope[src] is not None:
                continue
            if isinstance(src, (nodes.Tasklet, nodes.AccessNode)):
                keep.add(src)
                frontier.append(src)
    return keep


def _outer_plumbing(graph: SDFGState, pe: nodes.MapEntry, px: nodes.MapExit, orig_nsdfg: nodes.NestedSDFG):
    in_by: dict[str, list] = {}
    for e in graph.in_edges(orig_nsdfg):
        n_conn = e.dst_conn
        me_in_conn = e.src_conn.replace("OUT_", "IN_") if e.src_conn else None
        outer_edges = [ie for ie in graph.in_edges(pe) if ie.dst_conn == me_in_conn]
        in_by.setdefault(n_conn, []).extend((ie.src, ie.data, e.data) for ie in outer_edges)
    out_by: dict[str, list] = {}
    for e in graph.out_edges(orig_nsdfg):
        n_conn = e.src_conn
        mx_out_conn = e.dst_conn.replace("IN_", "OUT_") if e.dst_conn else None
        outer_edges = [oe for oe in graph.out_edges(px) if oe.src_conn == mx_out_conn]
        out_by.setdefault(n_conn, []).extend((oe.dst, oe.data, e.data) for oe in outer_edges)
    return in_by, out_by


def _wrap_tasklet_in_trivial_map(state: SDFGState, t: nodes.Tasklet):
    """Enclose a bare top-level ``Tasklet`` in a single-iteration map."""
    in_edges = list(state.in_edges(t))
    out_edges = list(state.out_edges(t))

    me, mx = state.add_map(f"{t.label}_wrap", {"_p": "0:1"})

    for idx, e in enumerate(in_edges):
        if e.data.is_empty():
            # An ordering edge crosses a scope without connectors: an IN_/OUT_ pair of empty memlets breaks once a
            # pass reroutes the edge on one side (QE vexx: InlineSDFG's order tasklets left IN_out_1 unpaired).
            state.remove_edge(e)
            state.add_nedge(e.src, me, mm.Memlet())
            if not state.edges_between(me, t):
                state.add_nedge(me, t, mm.Memlet())
            continue
        key = e.dst_conn or f"in_{idx}"
        in_c = f"IN_{key}"
        out_c = f"OUT_{key}"
        me.add_in_connector(in_c)
        me.add_out_connector(out_c)
        state.remove_edge(e)
        state.add_edge(e.src, e.src_conn, me, in_c, _copy.deepcopy(e.data))
        state.add_edge(me, out_c, t, e.dst_conn, _copy.deepcopy(e.data))

    for idx, e in enumerate(out_edges):
        if e.data.is_empty():
            state.remove_edge(e)
            if not state.edges_between(t, mx):
                state.add_nedge(t, mx, mm.Memlet())
            state.add_nedge(mx, e.dst, mm.Memlet())
            continue
        key = e.src_conn or f"out_{idx}"
        in_c = f"IN_{key}"
        out_c = f"OUT_{key}"
        mx.add_in_connector(in_c)
        mx.add_out_connector(out_c)
        state.remove_edge(e)
        state.add_edge(t, e.src_conn, mx, in_c, _copy.deepcopy(e.data))
        state.add_edge(mx, out_c, e.dst, e.dst_conn, _copy.deepcopy(e.data))

    if not state.edges_between(me, t):
        state.add_nedge(me, t, mm.Memlet())
    if not state.edges_between(t, mx):
        state.add_nedge(t, mx, mm.Memlet())


def _build_duplicate(
    graph: SDFGState,
    pe: nodes.MapEntry,
    px: nodes.MapExit,
    orig_nsdfg: nodes.NestedSDFG,
    orig_inner_state: SDFGState,
    keep: set[nodes.Node],
    outer_in_by: dict[str, list],
    outer_out_by: dict[str, list],
) -> tuple[nodes.MapEntry, nodes.MapExit]:
    new_inner_sdfg = SDFG(orig_nsdfg.sdfg.name + "_pn")
    for name, desc in orig_nsdfg.sdfg.arrays.items():
        new_inner_sdfg.add_datadesc(name, _copy.deepcopy(desc))
    for name, stype in orig_nsdfg.sdfg.symbols.items():
        if name not in new_inner_sdfg.symbols:
            new_inner_sdfg.add_symbol(name, stype)

    new_inner_state = new_inner_sdfg.add_state("body", is_start_block=True)
    nmap = _copy_state_contents(orig_inner_state, new_inner_state)

    to_remove = [nmap[n] for n in orig_inner_state.nodes() if n not in keep]
    for n in to_remove:
        for e in list(new_inner_state.in_edges(n)) + list(new_inner_state.out_edges(n)):
            new_inner_state.remove_edge(e)
    for n in to_remove:
        if n in new_inner_state.nodes():
            new_inner_state.remove_node(n)

    # Ordered: these become NestedSDFG connectors, i.e. generated function signatures.
    #  Plain-set iteration order varies with PYTHONHASHSEED and would change the ABI.
    used_in: OrderedSet[str] = OrderedSet()
    used_out: OrderedSet[str] = OrderedSet()
    for n in new_inner_state.nodes():
        if not isinstance(n, nodes.AccessNode):
            continue
        if n.data in orig_nsdfg.in_connectors and new_inner_state.out_degree(n) > 0:
            used_in.add(n.data)
        if n.data in orig_nsdfg.out_connectors and new_inner_state.in_degree(n) > 0:
            used_out.add(n.data)

    referenced: set[str] = set()
    for n in new_inner_state.nodes():
        if isinstance(n, nodes.AccessNode):
            referenced.add(n.data)
    for e in new_inner_state.edges():
        if e.data is not None and e.data.data:
            referenced.add(e.data.data)
    for name in list(new_inner_sdfg.arrays):
        if name not in referenced:
            try:
                new_inner_sdfg.remove_data(name, validate=False)
            except Exception:
                new_inner_sdfg.arrays.pop(name, None)

    new_map = _copy.deepcopy(pe.map)
    new_pe = nodes.MapEntry(new_map)
    new_px = nodes.MapExit(new_map)
    graph.add_node(new_pe)
    graph.add_node(new_px)

    new_nsdfg = graph.add_nested_sdfg(
        new_inner_sdfg, used_in, used_out, symbol_mapping=_copy.deepcopy(orig_nsdfg.symbol_mapping)
    )

    for conn in used_in:
        new_pe.add_in_connector("IN_" + conn)
        new_pe.add_out_connector("OUT_" + conn)
        for outer_access, outer_memlet, inner_memlet in outer_in_by.get(conn, []):
            graph.add_edge(outer_access, None, new_pe, "IN_" + conn, _copy.deepcopy(outer_memlet))
            graph.add_edge(new_pe, "OUT_" + conn, new_nsdfg, conn, _copy.deepcopy(inner_memlet))
    for conn in used_out:
        new_px.add_in_connector("IN_" + conn)
        new_px.add_out_connector("OUT_" + conn)
        for outer_access, outer_memlet, inner_memlet in outer_out_by.get(conn, []):
            graph.add_edge(new_nsdfg, conn, new_px, "IN_" + conn, _copy.deepcopy(inner_memlet))
            graph.add_edge(new_px, "OUT_" + conn, outer_access, None, _copy.deepcopy(outer_memlet))

    if not used_in:
        graph.add_nedge(new_pe, new_nsdfg, mm.Memlet())
    if not used_out:
        graph.add_nedge(new_nsdfg, new_px, mm.Memlet())

    return new_pe, new_px
