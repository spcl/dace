# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import copy
from collections import defaultdict
from collections.abc import Callable
from typing import Any

from ordered_set import OrderedSet

from dace import SDFG, SDFGState, data, properties
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.analysis import cfg
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.sdfg import forget_all_facts, memoize_facts
from dace.sdfg.validation import InvalidSDFGNodeError
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.dataflow import (
    RedundantArray,
    RedundantReadSlice,
    RedundantSecondArray,
    RedundantWriteSlice,
    RemoveSliceView,
    SqueezeViewRemove,
    UnsqueezeViewRemove,
)
from dace.transformation.passes import analysis as ap
from dace.transformation.passes.scope_write_through import write_through_scope_copies
from dace.transformation.transformation import SingleStateTransformation


def _state_has_read_write_sibling_carrier(state: SDFGState, exclude_data: str) -> bool:
    """Whether another container has distinct source and sink nodes whose implicit order a merge could lose."""
    by_name: dict[str, list[nodes.AccessNode]] = defaultdict(list)
    for n in state.nodes():
        if not isinstance(n, nodes.AccessNode):
            continue
        if n.data == exclude_data:
            continue
        desc = state.sdfg.arrays.get(n.data)
        if desc is None:
            continue
        by_name[n.data].append(n)
    for ans in by_name.values():
        has_read_only = any(state.in_degree(n) == 0 and state.out_degree(n) > 0 for n in ans)
        has_write_only = any(state.in_degree(n) > 0 and state.out_degree(n) == 0 for n in ans)
        if has_read_only and has_write_only:
            return True
    return False


def _is_war_carrier(state: SDFGState, data_name: str) -> bool:
    """Whether ``data_name`` has distinct read-only and write-only access nodes in ``state``."""
    anodes = [n for n in state.nodes() if isinstance(n, nodes.AccessNode) and n.data == data_name]
    has_read_only = any(state.in_degree(n) == 0 and state.out_degree(n) > 0 for n in anodes)
    has_write_only = any(state.in_degree(n) > 0 and state.out_degree(n) == 0 for n in anodes)
    return has_read_only and has_write_only


def _ordered_before(state: SDFGState, sources: list[nodes.Node], targets: list[nodes.Node]) -> bool:
    """True iff every node of ``targets`` is reachable in ``state`` from every node of ``sources``."""
    if not targets:
        return True
    for src in sources:
        reached = set(state.bfs_nodes(src))
        if any(t not in reached for t in targets):
            return False
    return True


def _copy_fold_races(state: SDFGState, source: str, copy: nodes.AccessNode, first: bool) -> bool:
    """Whether folding ``copy`` onto ``source`` could reorder a read past a write."""
    if not _is_war_carrier(state, source):
        return False
    if state.sdfg.arrays[copy.data].total_size == 1:
        return True
    anodes = [n for n in state.data_nodes() if n.data == source]
    if first:
        readers = [e.dst for n in anodes if state.in_degree(n) == 0 for e in state.out_edges(n)]
        return not _ordered_before(state, readers, [e.src for e in state.in_edges(copy)])
    writes = [n for n in anodes if state.in_degree(n) > 0]
    return not _ordered_before(state, [e.dst for e in state.out_edges(copy)], writes)


def _reread_fold_races(state: SDFGState, source: str, copy: nodes.AccessNode, first: bool) -> bool:
    """The case :func:`_is_war_carrier` does not see: ``source`` is written and then read again, so the value a
    read-only node of it holds is gone all the same. Folding races unless dataflow orders the old reads first."""
    anodes = [n for n in state.data_nodes() if n.data == source]
    old = [n for n in anodes if state.in_degree(n) == 0 and state.out_degree(n) > 0]
    again = [n for n in anodes if state.out_degree(n) > 0 and any(not e.data.is_empty() for e in state.in_edges(n))]
    if not old or not again:
        return False
    if first:
        readers = [e.dst for n in old for e in state.out_edges(n)]
        return not _ordered_before(state, readers, [e.src for e in state.in_edges(copy)])
    readers = [state.exit_node(e.dst) if isinstance(e.dst, nodes.EntryNode) else e.dst for e in state.out_edges(copy)]
    # The copy reads through its own source node: what was written on the way to that node is what it saw
    origins = [e.src for e in state.in_edges(copy)]
    later = [n for n in again if not all(n is o or o in state.bfs_nodes(n) for o in origins)]
    return not _ordered_before(state, readers, later)


def _view_fold_breaks_anti_dependence(state: SDFGState, view: nodes.AccessNode) -> bool:
    """Whether moving a fenced view's edges onto its WAR-carrier root could reorder a read past a write."""
    if not isinstance(state.sdfg.arrays.get(view.data), data.View):
        return False
    chain = sdutil.get_all_view_nodes(state, view)
    if not chain:
        return False
    inside = OrderedSet(chain)
    fenced = any(
        e.data.is_empty() and (e.src not in inside or e.dst not in inside) for n in chain for e in state.all_edges(n)
    )
    if not fenced:
        return False
    return _is_war_carrier(state, chain[-1].data)


@properties.make_properties
@transformation.explicit_cf_compatible
class ArrayElimination(ppl.Pass):
    """Merge duplicate accesses and eliminate redundant arrays, copies, and views."""

    CATEGORY: str = "Simplification"

    fold_ordered_copies = properties.Property(
        dtype=bool,
        default=False,
        desc="Also fold a copy of a WAR carrier whose reads are ordered before the carrier's write (canonicalization)",
    )

    nested = properties.Property(
        dtype=bool,
        default=False,
        desc="Also eliminate in every nested SDFG, for a caller that is not a recursive pipeline (canonicalization)",
    )

    write_through = properties.Property(
        dtype=bool,
        default=False,
        desc="Also fold a transient that leaves its map scope through one copy into the copied slice "
        "(canonicalization, see scope_write_through)",
    )

    def __init__(self, fold_ordered_copies: bool = False, nested: bool = False, write_through: bool = False):
        super().__init__()
        self.fold_ordered_copies = fold_ordered_copies
        self.nested = nested
        self.write_through = write_through

    def folding_races(self, state: SDFGState, source: str, copy: nodes.AccessNode, first: bool) -> bool:
        """Whether folding ``copy`` onto ``source`` could reorder a read past a write; without
        ``fold_ordered_copies`` any WAR carrier counts."""
        if _reread_fold_races(state, source, copy, first):
            return True
        if self.fold_ordered_copies:
            return _copy_fold_races(state, source, copy, first)
        return _is_war_carrier(state, source)

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Descriptors | ppl.Modifies.AccessNodes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified & ppl.Modifies.AccessNodes

    def depends_on(self):
        return [ap.StateReachability, ap.FindAccessStates]

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> set[str] | None:
        """Remove redundant arrays and access nodes, returning the affected descriptor names."""
        result: set[str] = set()
        for sd in sdfg.all_sdfgs_recursive() if self.nested else [sdfg]:
            self._eliminate_in_sdfg(sd, pipeline_results, result)
        return result or None

    def _eliminate_in_sdfg(self, sdfg: SDFG, pipeline_results: dict[str, Any], result: set[str]) -> None:
        reachable: dict[SDFGState, set[SDFGState]] = pipeline_results[ap.StateReachability.__name__][sdfg.cfg_id]
        # Get access nodes and modify set as pass continues
        access_sets: dict[str, set[SDFGState]] = pipeline_results[ap.FindAccessStates.__name__][sdfg.cfg_id]

        # Traverse SDFG backwards
        try:
            state_order = list(cfg.blockorder_topological_sort(sdfg, recursive=True, ignore_nonstate_blocks=True))
        except KeyError:
            return
        # Applies invalidate the facts shared by probes in this sweep.
        with memoize_facts(sdfg):
            self._eliminate_in_states(sdfg, state_order, access_sets, reachable, result)

        # If node is completely removed from graph, erase data descriptor
        for aname, desc in list(sdfg.arrays.items()):
            if not desc.transient:
                continue
            if isinstance(desc, data.Structure) and len(desc.members) > 0:
                continue
            if not isinstance(desc, (data.Array, data.Scalar, data.Structure)):
                continue
            if aname not in access_sets or not access_sets[aname]:
                sdfg.remove_data(aname, validate=False)
                result.add(aname)

    def _eliminate_in_states(
        self,
        sdfg: SDFG,
        state_order: list[SDFGState],
        access_sets: dict[str, set[SDFGState]],
        reachable: dict[SDFGState, set[SDFGState]],
        result: set[str],
    ) -> None:
        """The per-state sweep of :meth:`apply_pass`, under its facts memo."""
        # The containers each state accesses, in ``access_sets`` order: a state scans only its own instead of
        # every container. Membership only shrinks, and only for the state being processed.
        containers_by_state: dict[SDFGState, list[str]] = defaultdict(list)
        for s, accesses in access_sets.items():
            for accessing_state in accesses:
                containers_by_state[accessing_state].append(s)
        for state in reversed(state_order):
            # Find all data descriptors that will no longer be used after this state
            # ``(accesses & reach) - {state}`` is non-empty exactly when another accessing state is
            # reachable; scanning for one skips building a set of all of ``reach`` per container.
            removable_data: OrderedSet[str] = OrderedSet()
            reach = None
            for s in containers_by_state.get(state, ()):
                accesses = access_sets[s]
                if state not in accesses:
                    continue
                if reach is None:
                    reach = reachable[state]
                if not any(other is not state and other in reach for other in accesses):
                    removable_data.add(s)

            # A transient that only leaves its map scope through one copy into a slice becomes that slice
            only_here = [name for name in removable_data if access_sets[name] == {state}] if self.write_through else []
            for name in write_through_scope_copies(state, sdfg, only_here):
                access_sets[name].discard(state)
                result.add(name)

            # Find duplicate access nodes as an ordered list
            access_nodes: dict[str, list[nodes.AccessNode]] = defaultdict(list)
            for node in state.nodes():
                if isinstance(node, nodes.AccessNode):
                    access_nodes[node.data].append(node)

            # Merge source and sink access nodes
            removed_nodes = self.merge_access_nodes(state, access_nodes, lambda n: state.in_degree(n) == 0)
            removed_nodes |= self.merge_access_nodes(state, access_nodes, lambda n: state.out_degree(n) == 0)

            # Remove redundant views
            removed_nodes |= self.remove_redundant_views(sdfg, state, access_nodes)

            # Remove redundant copies and views
            removed_nodes |= self._remove_redundant_copies(sdfg, state, removable_data, access_nodes)

            # Update access set if all nodes were removed
            for aname, anodes in access_nodes.items():
                if len(set(anodes) - removed_nodes) == 0:
                    access_sets[aname].remove(state)

            if removed_nodes:
                result.update({n.data for n in removed_nodes})

    def report(self, pass_retval: set[str]) -> str:
        return f"Eliminated {len(pass_retval)} arrays: {pass_retval}."

    def merge_access_nodes(
        self,
        state: SDFGState,
        access_nodes: dict[str, list[nodes.AccessNode]],
        condition: Callable[[nodes.AccessNode], bool],
    ):
        """Merge accesses satisfying ``condition`` into the first matching node."""
        removed_nodes: set[nodes.AccessNode] = set()
        # Only nodes of one scope merge: a node in another scope is another place, and merging it would route an edge
        # across a scope exit. Merging removes nodes and adds edges within one scope, so these scopes stay valid.
        scope = state.scope_dict()
        groups: list[tuple[str, list[nodes.AccessNode]]] = []
        for data_container, all_nodes in access_nodes.items():
            by_scope: dict[nodes.Node | None, list[nodes.AccessNode]] = {}
            for node in all_nodes:
                by_scope.setdefault(scope[node], []).append(node)
            groups.extend((data_container, group) for group in by_scope.values())
        for data_container, nodeset in groups:
            if len(nodeset) > 1:
                # Merge all other access nodes to the first one that fits the condition, if one exists.
                first_node = None
                first_node_idx = 0
                for i, node in enumerate(nodeset[:-1]):
                    if condition(node):
                        first_node = node
                        first_node_idx = i
                        break
                if first_node is None:
                    continue

                # Merging non-transient accesses can lose their implicit read-before-write order.
                desc = state.sdfg.arrays.get(data_container)
                if desc is not None and not desc.transient:
                    if state.in_degree(first_node) == 0 and any(state.in_degree(n) > 0 for n in nodeset):
                        continue
                    if state.out_degree(first_node) == 0 and any(state.out_degree(n) > 0 for n in nodeset):
                        continue

                # Distinct readers can indirectly order a sibling carrier's read before its write. A shared consumer
                # already imposes that order, so only independent consumers need the guard.
                if state.in_degree(first_node) == 0 and len(nodeset) >= 2:
                    consumers = {e.dst for node in nodeset for e in state.out_edges(node)}
                    if len(consumers) > 1 and _state_has_read_write_sibling_carrier(state, data_container):
                        continue
                if state.out_degree(first_node) == 0 and len(nodeset) >= 2:
                    producers = {e.src for node in nodeset for e in state.in_edges(node)}
                    if len(producers) > 1 and _state_has_read_write_sibling_carrier(state, data_container):
                        continue

                for node in nodeset[first_node_idx + 1 :]:
                    if not condition(node):
                        continue

                    # A view connector can have only one edge. Check all view bindings before rewiring anything, so a
                    # mismatch declines the whole node merge rather than leaving a partial merge behind.
                    edges: list[MultiConnectorEdge[Memlet]] = state.all_edges(node)
                    view_mismatch = False
                    for edge in edges:
                        other_edges: list[MultiConnectorEdge[Memlet]] = []
                        if edge.dst is node and edge.dst_conn == "views":
                            other_edges = list(state.in_edges_by_connector(first_node, "views"))
                        elif edge.src is node and edge.src_conn == "views":
                            other_edges = list(state.out_edges_by_connector(first_node, "views"))
                        else:
                            continue
                        if len(other_edges) != 1:
                            raise InvalidSDFGNodeError(
                                "Multiple edges connected to views connector",
                                state.sdfg,
                                state.block_id,
                                state.node_id(first_node),
                            )
                        if other_edges[0].data != edge.data:
                            view_mismatch = True
                            break
                    if view_mismatch:
                        continue

                    # Matching view edges need no copy; every other edge moves to the merged node with a fresh memlet.
                    for edge in edges:
                        if edge.dst is node:
                            if edge.dst_conn != "views":
                                state.add_edge(
                                    edge.src, edge.src_conn, first_node, edge.dst_conn, copy.deepcopy(edge.data)
                                )
                        elif edge.src_conn != "views":
                            state.add_edge(first_node, edge.src_conn, edge.dst, edge.dst_conn, copy.deepcopy(edge.data))
                    state.remove_node(node)
                    removed_nodes.add(node)
        for data_container in access_nodes:
            access_nodes[data_container] = [n for n in access_nodes[data_container] if n not in removed_nodes]
        return removed_nodes

    def remove_redundant_views(self, sdfg: SDFG, state: SDFGState, access_nodes: dict[str, list[nodes.AccessNode]]):
        """Remove slice views representable by memlets."""
        removed_nodes: set[nodes.AccessNode] = set()
        xforms = [RemoveSliceView()]
        state_id = state.block_id
        # A linear scan per read; no transformation applied below adds or removes a region.
        cfg_id = state.parent_graph.cfg_id

        for nodeset in access_nodes.values():
            for anode in list(nodeset):
                if _view_fold_breaks_anti_dependence(state, anode):
                    continue
                for xform in xforms:
                    # Quick path to setup match
                    candidate = {type(xform).view: anode}
                    xform.setup_match(sdfg, cfg_id, state_id, candidate, 0, override=True)

                    # Try to apply
                    if xform.can_be_applied(state, 0, sdfg):
                        self._apply_forgetting_facts(xform, state, sdfg)
                        removed_nodes.add(anode)
                        nodeset.remove(anode)
        return removed_nodes

    def remove_redundant_copies(
        self, sdfg: SDFG, state: SDFGState, removable_data: set[str], access_nodes: dict[str, list[nodes.AccessNode]]
    ):
        """Remove redundant copies and views."""
        with memoize_facts(sdfg):
            return self._remove_redundant_copies(sdfg, state, removable_data, access_nodes)

    @staticmethod
    def _apply_forgetting_facts(xform: SingleStateTransformation, state: SDFGState, sdfg: SDFG) -> Any:
        with memoize_facts(sdfg, active=False):
            ret = xform.apply(state, sdfg)
        forget_all_facts(sdfg)
        return ret

    def _remove_redundant_copies(
        self, sdfg: SDFG, state: SDFGState, removable_data: set[str], access_nodes: dict[str, list[nodes.AccessNode]]
    ):
        removed_nodes: set[nodes.AccessNode] = set()
        state_id = state.block_id
        # A linear scan per read; no transformation applied below adds or removes a region.
        cfg_id = state.parent_graph.cfg_id

        # Transformations that remove the first access node
        xforms_first: list[SingleStateTransformation] = [RedundantWriteSlice(), UnsqueezeViewRemove(), RedundantArray()]
        # Transformations that remove the second access node
        xforms_second: list[SingleStateTransformation] = [
            RedundantReadSlice(),
            SqueezeViewRemove(),
            RedundantSecondArray(),
        ]

        # Try the different redundant copy/view transformations on the node
        removed = {1}
        while removed:
            removed = set()
            for aname in removable_data:
                if aname not in access_nodes:  # May be in inter-state edges
                    continue
                for anode in access_nodes[aname]:
                    if anode in removed_nodes:
                        continue
                    if anode not in state.nodes():
                        removed_nodes.add(anode)
                        continue

                    if state.out_degree(anode) == 1:
                        succ = state.successors(anode)[0]
                        if isinstance(succ, nodes.AccessNode):
                            if self.folding_races(state, succ.data, anode, first=True):
                                continue  # folding anode onto a WAR carrier would reorder a read past a write
                            for xform in xforms_first:
                                # Quick path to setup match
                                candidate = {type(xform).in_array: anode, type(xform).out_array: succ}
                                xform.setup_match(sdfg, cfg_id, state_id, candidate, 0, override=True)

                                # Try to apply
                                if xform.can_be_applied(state, 0, sdfg):
                                    ret = self._apply_forgetting_facts(xform, state, sdfg)
                                    if ret is not None:  # A view was created
                                        continue
                                    removed_nodes.add(anode)
                                    removed.add(anode)
                                    break

                    if anode in removed_nodes:  # Node was removed, skip second check
                        continue

                    if state.in_degree(anode) == 1:
                        pred = state.predecessors(anode)[0]
                        if isinstance(pred, nodes.AccessNode):
                            if self.folding_races(state, pred.data, anode, first=False):
                                continue  # folding anode onto a WAR carrier would reorder a read past a write
                            for xform in xforms_second:
                                # Quick path to setup match
                                candidate = {type(xform).in_array: pred, type(xform).out_array: anode}
                                xform.setup_match(sdfg, cfg_id, state_id, candidate, 0, override=True)

                                # Try to apply
                                if xform.can_be_applied(state, 0, sdfg):
                                    ret = self._apply_forgetting_facts(xform, state, sdfg)
                                    if ret is not None:  # A view was created
                                        continue
                                    removed_nodes.add(anode)
                                    removed.add(anode)
                                    break

        return removed_nodes
