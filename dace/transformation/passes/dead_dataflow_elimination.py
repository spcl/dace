# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later

import ast
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from ordered_set import OrderedSet

from dace import SDFG, Memlet, SDFGState, data, dtypes, properties, subsets, symbolic
from dace.frontend.python import astutils
from dace.sdfg import infer_types, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.analysis import cfg
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.sdfg import interstate_bound_names, memoize_facts
from dace.sdfg.state import ControlFlowBlock, LoopRegion
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes import analysis as ap
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.analysis.reachability import ReachSet

__all__ = [
    "DeadDataflowElimination",
    "block_reads",
    "bound_names",
    "keep_scope_order",
    "known_range",
    "provably_disjoint",
    "refresh_enclosing_reads",
    "views_of",
]

PROTECTED_NAMES = {"__pystate"}  #: A set of names that are not allowed to be erased


class Readers:
    """Per container, the blocks whose ``AccessSets`` entry reads it, kept while the read sets shrink or are renewed."""

    def __init__(self, access_sets: dict[ControlFlowBlock, tuple[OrderedSet[str], OrderedSet[str]]]) -> None:
        self.access_sets = access_sets
        self.blocks: dict[str, dict[ControlFlowBlock, None]] = defaultdict(dict)
        for block, (reads, _) in access_sets.items():
            for name in reads:
                self.blocks[name][block] = None

    def replace(self, block: ControlFlowBlock, reads: OrderedSet[str]) -> None:
        """Set the read set of ``block``."""
        old, writes = self.access_sets[block]
        for name in old - reads:
            del self.blocks[name][block]
        for name in reads - old:
            self.blocks[name][block] = None
        self.access_sets[block] = (reads, writes)

    def read_in(self, name: str, blocks: set[ControlFlowBlock]) -> bool:
        return any(block in blocks for block in self.blocks.get(name, ()))


def refresh_enclosing_reads(sdfg: SDFG, state: SDFGState, readers: Readers) -> None:
    """Replace the read sets of ``state`` and of every region enclosing it in ``sdfg`` with fresh ``AccessSets`` ones.

    A loop body's descendants include its enclosing regions, whose read sets still name what the body just stopped
    reading. Write sets and every other block's entry stay as the pass left them.
    """
    fresh = ap.AccessSets().apply_pass(sdfg, {})
    block = state
    while block is not None and block is not sdfg and block in fresh:
        readers.replace(block, fresh[block][0])
        block = block.parent_graph


def keep_scope_order(state: SDFGState, entered: OrderedSet[tuple[nodes.Node, nodes.Node]]) -> None:
    """Orders each live scope entry after the source of a removed path into it by an empty edge, where nothing else
    does and something writes the source: CloudSC's dead first ``zratio`` read ``zsinksum`` inside a live map, the only
    order between the sum into ``zsinksum`` and the reset the map's ordering edge leads to."""
    live = set(state.nodes())
    for src, entry in entered:
        if src not in live or entry not in live or state.in_degree(src) == 0:
            continue
        seen, stack = {src}, [src]
        while stack and entry not in seen:
            for succ in state.successors(stack.pop()):
                if succ not in seen:
                    seen.add(succ)
                    stack.append(succ)
        if entry not in seen:
            state.add_nedge(src, entry, Memlet())


def bound_names(sdfg: SDFG) -> set[str]:
    """The symbols a scope, loop or interstate edge of ``sdfg`` rebinds: a subset naming one is not one range."""
    names = interstate_bound_names(sdfg)
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, nodes.MapEntry):
                names.update(node.map.params)
                names.update(c for c in node.in_connectors if not c.startswith("IN_"))
            elif isinstance(node, nodes.ConsumeEntry):
                names.add(node.consume.pe_index)
    for region in sdfg.all_control_flow_regions():
        if isinstance(region, LoopRegion) and region.loop_variable:
            names.add(region.loop_variable)
    return names


def known_range(subset: Any, bound: set[str]) -> bool:
    """Whether ``subset`` is one range over symbols nothing rebinds."""
    return isinstance(subset, subsets.Range) and not {str(s) for s in subset.free_symbols} & bound


def provably_disjoint(write: subsets.Range, read: subsets.Range) -> bool:
    """Whether some dimension of ``write`` and ``read`` is apart by a positive constant gap."""
    for (wb, we, _), (rb, re, _) in zip(write, read):
        for gap in (wb - re, rb - we):
            value = symbolic.simplify(gap)
            if not symbolic.issymbolic(value) and value > 0:
                return True
    return False


def views_of(state: SDFGState, name: str) -> bool:
    """Whether a view in ``state`` binds ``name``: its reads go under another name."""
    return any(
        isinstance(n.desc(state.sdfg), data.View)
        and sdutil.get_view_edge(state, n) is not None
        and sdutil.get_view_edge(state, n).data.data == name
        for n in state.data_nodes()
    )


def block_reads(block: ControlFlowBlock, name: str, bound: set[str]) -> list[subsets.Range] | None:
    """The subsets of ``name`` that ``block`` reads in its dataflow, a write-conflict-resolved store being none;
    ``None`` where one is not a known range (:func:`known_range`) or its control flow reads ``name``."""
    from dace.transformation.passes.canonicalize.dead_stores import (
        blocks_within,  # Avoid a cycle: dead_stores runs this pass
    )

    within = list(blocks_within(block))
    if any(name in loop_analysis.control_reads(inner, nested=False) for inner in within):
        return None
    states = [inner for inner in within if isinstance(inner, SDFGState)]
    out = []
    for state in states:
        if views_of(state, name):
            return None
        for node in state.data_nodes():
            if node.data != name:
                continue
            for edge in state.out_edges(node):
                if edge.data.is_empty():
                    continue
                subset = edge.data.get_src_subset(edge, state)
                if not known_range(subset, bound):
                    return None
                out.append(subset)
    return out


@dataclass(unsafe_hash=True)
@properties.make_properties
@transformation.explicit_cf_compatible
class DeadDataflowElimination(ppl.ControlFlowRegionPass):
    """
    Removes unused computations from SDFG states.

    Traverses the graph backwards, removing any computations that result in transient descriptors
    that are not used again. Removal propagates through scopes (maps), tasklets, and optionally library nodes.
    """

    CATEGORY: str = "Simplification"

    #: The reachability result :attr:`reachable_by_region` was tied to, and that table keyed by region.
    reachability_tied_to: dict | None = field(default=None, init=False, hash=False, compare=False, repr=False)
    reachable_by_region: dict | None = field(default=None, init=False, hash=False, compare=False, repr=False)
    #: Per SDFG, its rebound symbols and interstate reads, walked once per application (removals only shrink them).
    shared_by_sdfg: dict = field(default_factory=dict, init=False, hash=False, compare=False, repr=False)
    #: The readers of each container, of the ``AccessSets`` result of the running application.
    readers: Readers | None = field(default=None, init=False, hash=False, compare=False, repr=False)

    skip_library_nodes = properties.Property(
        dtype=bool,
        default=False,
        category="Applicability",
        desc="If True, does not remove library nodes if their results are unused. "
        "Otherwise removes library nodes without side effects.",
    )
    remove_persistent_memory = properties.Property(
        dtype=bool,
        default=False,
        category="Applicability",
        desc="If True, marks code with Persistent allocation lifetime as dead",
    )
    converge_self_reaching_states = properties.Property(
        dtype=bool,
        default=False,
        category="Applicability",
        desc="If True, a state that reaches itself (a loop body) is re-examined against its refreshed read set "
        "until no node dies, instead of leaving each exposed dead link to the next pipeline round.",
    )

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        # If dataflow or states changed, new dead code may be exposed
        return modified & (ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.CFG)

    def depends_on(self) -> list[type[ppl.Pass]]:
        return [ap.ControlFlowBlockReachability, ap.AccessSets]

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[int, Any] | None:
        """Visit every region, reading each one's reachability by the region rather than by its ``cfg_id``.

        The reachability is keyed by the ``cfg_id`` each region had when it was computed, but removing a dead
        nested SDFG takes its regions out of the CFG list and shifts the ``cfg_id`` of every region listed
        after it. Looked up by the shifted id, a later region reads another region's table, reaches nothing,
        and every write it makes looks dead. So the tables are tied to their regions before anything is removed.

        They are tied once per reachability result, not once per call: simplify applies this pass to every SDFG of
        the hierarchy in turn, all with the result computed before the first application, so from the second call
        on the ids it was keyed by no longer match the list. The regions are still the same objects.
        """
        reachability = pipeline_results.get(ap.ControlFlowBlockReachability.__name__)
        if reachability is None:
            self.reachable_by_region = None
        elif self.reachability_tied_to is not reachability:
            self.reachability_tied_to = reachability
            self.reachable_by_region = {
                cfg: reachability[cfg_id] for cfg_id, cfg in enumerate(sdfg.cfg_list) if cfg_id in reachability
            }
        self.shared_by_sdfg = {}
        self.readers = None
        # Only dataflow is removed: no symbol, descriptor or interstate edge changes, so the facts derived once per
        # SDFG of the tree serve every coverage proof of every region (a per-region memo re-derived them per region)
        with memoize_facts(sdfg):
            return super().apply_pass(sdfg, pipeline_results)

    def region_reachability(
        self, region, pipeline_results: dict[str, Any]
    ) -> dict[ControlFlowBlock, set[ControlFlowBlock]]:
        """``region``'s block reachability: the table tied to it when the result was first read, else by ``cfg_id``."""
        by_region = self.reachable_by_region
        if by_region is not None and region in by_region:
            return by_region[region]
        return pipeline_results[ap.ControlFlowBlockReachability.__name__][region.cfg_id]

    def apply(self, region, pipeline_results):
        return self.eliminate(region, pipeline_results)

    def eliminate(self, region, pipeline_results):
        """
        Removes unreachable dataflow throughout SDFG states.

        :param sdfg: The SDFG to modify.
        :param pipeline_results: If in the context of a ``Pipeline``, a dictionary that is populated with prior Pass
                                 results as ``{Pass subclass name: returned object from pass}``. If not run in a
                                 pipeline, an empty dictionary is expected.
        :return: A dictionary mapping states to removed data descriptor names, or None if nothing changed.
        """
        # Depends on the following analysis passes:
        #  * Control flow block reachability
        #  * Read/write access sets per block
        sdfg = region if isinstance(region, SDFG) else region.sdfg
        reachable: dict[ControlFlowBlock, set[ControlFlowBlock]] = self.region_reachability(region, pipeline_results)
        access_sets: dict[ControlFlowBlock, tuple[set[str], set[str]]] = pipeline_results[ap.AccessSets.__name__]
        result: dict[SDFGState, set[str]] = defaultdict(set)
        shared = self.shared_by_sdfg.setdefault(sdfg, {})
        if self.readers is None or self.readers.access_sets is not access_sets:
            self.readers = Readers(access_sets)
        readers = self.readers

        # Traverse region backwards
        try:
            state_order: list[SDFGState] = list(
                cfg.blockorder_topological_sort(region, recursive=False, ignore_nonstate_blocks=True)
            )
        except KeyError:
            return None
        for state in reversed(state_order):
            while True:
                # Analysis

                # Compute states where memory will no longer be read
                writes = access_sets[state][1]
                descendants = reachable[state]
                no_longer_used: set[str] = {name for name in writes if not readers.read_in(name, descendants)}

                # Subset liveness: a write into a transient that no later read can see is dead on its own
                removed_writes = self.remove_unread_writes(sdfg, state, descendants, access_sets, shared)
                if removed_writes:
                    result[state].update(removed_writes)

                # Compute dead nodes
                dead_nodes: list[nodes.Node] = []

                # Propagate deadness backwards within a state
                for node in sdutil.dfs_topological_sort(state, reverse=True):
                    if self._is_node_dead(node, sdfg, state, dead_nodes, no_longer_used, access_sets[state]):
                        dead_nodes.append(node)

                # Data that a live view writes to stays (the view writes through it). It precedes the view in the
                # backward traversal, so the view's liveness is only known now (and a view of a view revives the next).
                revived = True
                while revived:
                    revived = False
                    for node in dead_nodes:
                        if isinstance(node, nodes.AccessNode) and any(
                            isinstance(e.src, nodes.AccessNode)
                            and isinstance(sdfg.arrays[e.src.data], data.View)
                            and e.src not in dead_nodes
                            for e in state.in_edges(node)
                        ):
                            dead_nodes.remove(node)
                            revived = True
                            break

                # Scope exit nodes are only dead if their corresponding entry nodes are
                live_nodes = set()
                for node in dead_nodes:
                    if isinstance(node, nodes.ExitNode) and state.entry_node(node) not in dead_nodes:
                        live_nodes.add(node)
                dead_nodes = dtypes.deduplicate([n for n in dead_nodes if n not in live_nodes])
                # An entry is dead only with its whole scope: a live node inside may hang off a dead one by an order
                # edge alone, and the exit still carries its writes out (CloudSC's zsinksum fill beside zmax)
                if any(isinstance(n, nodes.EntryNode) for n in dead_nodes):
                    children = state.scope_children()
                    dead_set = set(dead_nodes)
                    dead_nodes = [
                        n
                        for n in dead_nodes
                        if not isinstance(n, nodes.EntryNode)
                        or all(c in dead_set or c is state.exit_node(n) for c in children[n])
                    ]
                # A dead entry takes its exit along, whose order edges ``keep_order_through`` moves
                dead_nodes += [state.exit_node(n) for n in dead_nodes if isinstance(n, nodes.EntryNode)]
                dead_nodes = dtypes.deduplicate(dead_nodes)

                if not dead_nodes:
                    break
                nodes_before = state.number_of_nodes()

                # Remove nodes while preserving scopes
                scopes_to_reconnect: OrderedSet[nodes.Node] = OrderedSet()
                for node in state.nodes():
                    # Look for scope exits that will be disconnected
                    if isinstance(node, nodes.ExitNode) and node not in dead_nodes:
                        if any(n in dead_nodes for n in state.predecessors(node)):
                            scopes_to_reconnect.add(node)

                # Two types of scope disconnections may occur:
                # 1. Two scope exits will no longer be connected
                # 2. A predecessor of dead nodes is in a scope and not connected to its exit
                # Case (1) is taken care of by ``remove_memlet_path``
                # Case (2) is handled below
                # Reconnect scopes
                if scopes_to_reconnect:
                    schildren = state.scope_children()
                    for exit_node in scopes_to_reconnect:
                        entry_node = state.entry_node(exit_node)
                        for node in schildren[entry_node]:
                            if node is exit_node:
                                continue
                            if isinstance(node, nodes.EntryNode):
                                node = state.exit_node(node)
                            # If node will be disconnected from exit node, add an empty memlet
                            if all(succ in dead_nodes for succ in state.successors(node)):
                                state.add_nedge(node, exit_node, Memlet())

                # A node only dead ones precede stays in its scope: the order below drops a pair without a conflict
                gone = set(dead_nodes)
                for node in dtypes.deduplicate([succ for dead in dead_nodes for succ in state.successors(dead)]):
                    if node in gone or isinstance(node, nodes.ExitNode):
                        continue
                    if all(pred in gone for pred in state.predecessors(node)):
                        entry_node = state.entry_node(node)
                        if entry_node is not None and entry_node not in gone:
                            state.add_nedge(entry_node, node, Memlet())

                # Before the memlet paths go: a dead node may carry the only order between two live ones
                state.keep_order_through(dead_nodes)

                # Removal
                predecessor_nsdfgs: dict[nodes.NestedSDFG, set[str]] = defaultdict(set)
                # (source, scope entry) of each removed path that entered a live scope: the scope may have been
                # ordered after that source by this path alone (a dead read inside a live map)
                entered: OrderedSet[tuple[nodes.Node, nodes.Node]] = OrderedSet()
                for node in dead_nodes:
                    # Remove memlet paths and connectors pertaining to dead nodes
                    try:
                        for e in state.in_edges(node):
                            mtree = state.memlet_tree(e)
                            for leaf in mtree.leaves():
                                path = state.memlet_path(leaf)
                                if (
                                    isinstance(path[0].dst, nodes.EntryNode)
                                    and path[0].src not in dead_nodes
                                    and path[0].dst not in dead_nodes
                                ):
                                    entered.add((path[0].src, path[0].dst))
                                # Keep track of predecessors of removed nodes for connector pruning
                                # A token edge has no connector to prune
                                if isinstance(leaf.src, nodes.NestedSDFG):
                                    if not leaf.data.is_empty() and leaf.src_conn is not None:
                                        predecessor_nsdfgs[leaf.src].add(leaf.src_conn)

                                # Pruning connectors on tasklets sometimes needs to change their code.
                                # A ``None`` src_conn is a dependency/empty edge with no connector to
                                # prune, so skip the type-inference hint (which cannot infer a type for a
                                # missing connector and would raise) and just drop the memlet path below.
                                elif isinstance(leaf.src, nodes.Tasklet) and leaf.src_conn is not None:
                                    ctype = infer_types.infer_out_connector_type(sdfg, state, leaf.src, leaf.src_conn)
                                    # Add definition
                                    if leaf.src.code.language == dtypes.Language.CPP:
                                        if ctype is None:
                                            raise NotImplementedError(
                                                f'Cannot eliminate dead connector "{leaf.src_conn}" on '
                                                "tasklet due to connector type inference failure."
                                            )
                                        leaf.src.code.code = f"{ctype.as_arg(leaf.src_conn)};\n" + leaf.src.code.code
                                    elif leaf.src.code.language == dtypes.Language.Python:
                                        if ctype is not None:
                                            # ASTFindReplace won't do any replacement (note that repldict is empty), it is
                                            # used only to check if leaf.src_conn is used in tasklet's code.
                                            ast_find = astutils.ASTFindReplace(
                                                repldict={}, trigger_names={leaf.src_conn}
                                            )
                                            # if leaf.src_conn is found in leaf.src.code.code
                                            try:
                                                for code in leaf.src.code.code:
                                                    ast_find.generic_visit(code)
                                            except astutils.NameFound:
                                                # then add the hint expression
                                                leaf.src.code.code = (
                                                    ast.parse(f"{leaf.src_conn}: dace.{ctype.to_string()}\n").body
                                                    + leaf.src.code.code
                                                )
                                    else:
                                        raise NotImplementedError(
                                            f'Cannot eliminate dead connector "{leaf.src_conn}" on '
                                            "tasklet due to its code language."
                                        )
                                state.remove_memlet_path(leaf)

                        # Remove the node itself as necessary; the order through the dead set is kept above
                        state.detach_node(node)
                    except KeyError:  # Node already removed
                        continue

                result[state].update(dead_nodes)
                keep_scope_order(state, entered)

                # Remove access nodes left without data after elimination: an isolated one, or a sink whose only
                # in-edges are empty memlets, which order nothing once the node is neither read nor written.
                # Sinks first: removing one can leave its ordering predecessor such a node too.
                access_nodes = set(state.data_nodes())
                stack = [n for n in state.data_nodes() if state.out_degree(n) == 0]
                while stack:
                    node = stack.pop()
                    if node not in result[state] and all(e.data.is_empty() for e in state.in_edges(node)):
                        preds = [e.src for e in state.in_edges(node)]
                        for edge in list(state.in_edges(node)):
                            state.remove_edge(edge)
                        state.remove_node(node)
                        result[state].add(node)
                        stack += [p for p in preds if isinstance(p, nodes.AccessNode) and state.out_degree(p) == 0]

                # Prune now-dead connectors
                for node, dead_conns in predecessor_nsdfgs.items():
                    for conn in dead_conns:
                        # If removed connector belonged to a nested SDFG, and no other input connector shares name,
                        # make nested data transient (dead dataflow elimination would remove internally as necessary)
                        if conn not in node.in_connectors:
                            node.sdfg.arrays[conn].transient = True

                # Update read sets for the predecessor states to reuse
                remaining_access_nodes = {n for n in (access_nodes - result[state]) if state.out_degree(n) > 0}
                remaining_data_containers = {node.data for node in remaining_access_nodes}
                removed_data_containers = {
                    n.data
                    for n in result[state]
                    if isinstance(n, nodes.AccessNode)
                    and n not in remaining_access_nodes
                    and n.data not in remaining_data_containers
                }
                readers.replace(state, access_sets[state][0] - removed_data_containers)
                # A loop body is its own descendant: its refreshed reads can expose the next dead link now. Only a
                # state that lost nodes goes again, so the loop ends.
                if (
                    not self.converge_self_reaching_states
                    or state not in reachable[state]
                    or state.number_of_nodes() == nodes_before
                ):
                    break
                refresh_enclosing_reads(sdfg, state, readers)

        return result or None

    def remove_unread_writes(
        self,
        sdfg: SDFG,
        state: SDFGState,
        descendants: set[ControlFlowBlock],
        access_sets: dict[ControlFlowBlock, tuple[set[str], set[str]]],
        shared: dict[str, set[str]],
    ) -> list[MultiConnectorEdge]:
        """Remove each write into a transient whose subset provably intersects no later plain read of it: in this state
        (any reader not upstream of the write) or in a block reachable from it. A read naming a rebound symbol, or one
        through a view or control flow, counts as the whole container, so a container read in full keeps every write.

        :returns: the removed write edges.
        """
        removed = []
        later: dict[str, list[subsets.Range] | None] = {}
        # Copy sources removed with their copy below, which this loop may not reach yet
        dropped: OrderedSet[nodes.AccessNode] = OrderedSet()
        for node in list(state.data_nodes()):
            desc = sdfg.arrays[node.data]
            if node in dropped or type(desc) is not data.Array or not desc.transient or node.data in PROTECTED_NAMES:
                continue
            if not self.remove_persistent_memory and desc.lifetime in (
                dtypes.AllocationLifetime.Persistent,
                dtypes.AllocationLifetime.External,
            ):
                continue
            for edge in list(state.in_edges(node)):
                if edge.data.is_empty() or edge.dst_conn == "set":
                    continue
                source = state.memlet_path(edge)[0].src
                if not isinstance(source, (nodes.Tasklet, nodes.AccessNode)) or (
                    isinstance(source, nodes.Tasklet) and source.has_side_effects(sdfg)
                ):
                    continue
                written = edge.data.get_dst_subset(edge, state)
                if not isinstance(written, subsets.Range) or written.covers(
                    subsets.Range.from_array(desc), sdfg.facts()
                ):
                    continue
                if "bound" not in shared:
                    shared["bound"] = bound_names(sdfg)
                bound = shared["bound"]
                if not known_range(written, bound):
                    continue
                # An interstate edge reads a container as a whole: its condition and assignments index it outside dataflow
                if "edge_reads" not in shared:
                    shared["edge_reads"] = {
                        n for e in sdfg.all_interstate_edges() for n in e.data.used_arrays(sdfg.arrays)
                    }
                if node.data in shared["edge_reads"]:
                    continue
                reads = self.later_reads(state, node, bound, descendants, access_sets, later)
                if reads is None or not all(provably_disjoint(written, read) for read in reads):
                    continue
                state.remove_memlet_path(edge, remove_orphans=False)
                removed.append(edge)
                # The write also ordered what leads to it before what the node leads to
                if state.out_degree(node):
                    state.add_order_if_needed(edge.src, node)
                    # A tasklet left with that order alone would stay for it: its neighbours take the order
                    if edge.src is source and isinstance(source, nodes.Tasklet):
                        if not source.in_connectors and not source.out_connectors:
                            state.remove_node(source)
                # Drop an orphaned copy source, or a writeless source whose remaining edges only order its successors.
                if isinstance(source, nodes.AccessNode) and state.degree(source) == 0:
                    state.remove_node(source)
                    dropped.add(source)
                if all(e.data.is_empty() for e in state.all_edges(node)):
                    state.remove_node(node)
                    break
        return removed

    @staticmethod
    def later_reads(
        state: SDFGState,
        node: nodes.AccessNode,
        bound: set[str],
        descendants: set[ControlFlowBlock],
        access_sets: dict[ControlFlowBlock, tuple[set[str], set[str]]],
        later: dict[str, list[subsets.Range] | None],
    ) -> list[subsets.Range] | None:
        """The plain reads of ``node``'s container after ``node``: in ``state`` and in the blocks it reaches."""
        name = node.data
        if name not in later:
            found: list[subsets.Range] | None = []
            # Their order does not reach the verdict, so a deferred reach set is read off its bitset
            for block in descendants.unordered() if isinstance(descendants, ReachSet) else descendants:
                if found is None:
                    break
                if block is state or name not in access_sets[block][0]:
                    continue
                inner = block_reads(block, name, bound)
                found = None if inner is None else found + inner
            later[name] = found
        reads = later[name]
        if reads is None:
            return None
        if views_of(state, name):
            return None
        # A state that reaches itself (a loop body) runs its upstream readers again after this write
        upstream = () if state in descendants else sdutil.find_upstream_nodes(node, state)
        for other in state.data_nodes():
            if other.data != name or (other is not node and other in upstream):
                continue
            for edge in state.out_edges(other):
                if edge.data.is_empty():
                    continue
                subset = edge.data.get_src_subset(edge, state)
                if not known_range(subset, bound):
                    return None
                reads = [*reads, subset]
        return reads

    def report(self, pass_retval: dict[SDFGState, set[str]]) -> str:
        n = sum(len(v) for v in pass_retval.values())
        return f"Eliminated {n} nodes in {len(pass_retval)} states: {pass_retval}"

    @staticmethod
    def _closes_scope_only(node: nodes.Node, edge: MultiConnectorEdge) -> bool:
        # A Python tasklet without outputs computes nothing: the empty edge to its exit only closes the scope
        return (
            isinstance(node, nodes.Tasklet)
            and node.language is dtypes.Language.Python
            and not node.out_connectors
            and isinstance(edge.dst, nodes.ExitNode)
            and edge.data.is_empty()
        )

    @staticmethod
    def orders_only(state: SDFGState, node: nodes.Node, edge: MultiConnectorEdge) -> bool:
        # An order out of a Python tasklet that computes (a WAR order from a reader) lives only as long as its values
        return (
            isinstance(node, nodes.Tasklet)
            and node.language is dtypes.Language.Python
            and bool(node.in_connectors or node.out_connectors)
            and edge.data.is_empty()
        )

    def _is_node_dead(
        self,
        node: nodes.Node,
        sdfg: SDFG,
        state: SDFGState,
        dead_nodes: set[nodes.Node],
        no_longer_used: set[str],
        access_set: tuple[set[str], set[str]],
    ) -> bool:
        # Conditions for dead node:
        # * All successors are dead
        # * Access node that can no longer be read
        #   * Sub-case: Persistent allocation lifetime may block this, if configured
        # * Dead tasklets may not contain any callbacks
        # * Library nodes being dead depend on configuration (and side-effects)

        # Check that all successors are dead. AccessNodes get one exception: an outgoing EMPTY edge
        # only enforces execution order (no data flows on it), so a live successor reached solely
        # that way does not keep an otherwise-unread AccessNode alive, provided its producers die too.
        # Scope-structural nodes (map entries/exits, tasklets, library nodes) keep the strict rule:
        # their empty edges can express scope membership, not just ordering, and dropping one could
        # orphan the scope (e.g. a MapEntry feeding a live Tasklet through an empty dependency edge).
        if isinstance(node, nodes.AccessNode):
            for e in state.out_edges(node):
                if e.dst in dead_nodes:
                    continue
                if not e.data.is_empty():
                    return False
                # An empty edge between two AccessNodes of the same data forwards the value through
                # the shared descriptor; the destination is a real consumer even though no memlet
                # carries the data. Treat it as live so an initializing access node is not removed
                # while a sibling access node still reads the same data.
                if isinstance(e.dst, nodes.AccessNode) and e.dst.data == node.data:
                    return False
        elif any(
            e.dst not in dead_nodes and not self._closes_scope_only(node, e) and not self.orders_only(state, node, e)
            for e in state.out_edges(node)
        ):
            return False

        # Determine on a case-by-case basis
        if isinstance(node, nodes.LibraryNode):
            # Library nodes must not have any side effects to be considered dead
            if self.skip_library_nodes:
                return False
            return not node.has_side_effects(sdfg)
        elif isinstance(node, (nodes.Tasklet, nodes.NestedSDFG)):
            # If a tasklet has any callbacks, mark as "live" due to potential side effects; a nested SDFG for what it
            # holds (the abort guard of a lifted check loop writes nothing, so nothing else keeps it)
            return not node.has_side_effects(sdfg)

        elif isinstance(node, nodes.AccessNode):
            # Search for names that are disallowed to remove
            if node.data in PROTECTED_NAMES:
                return False

            # Neither read nor written: every in-edge is empty and nothing follows it. Such a node holds no value
            # and orders nothing after it, so it is dead whatever its data's transience or lifetime -- and it must
            # not keep the producers of its ordering edges alive.
            # Only plain data reached through ordering edges: an empty edge out of a code node (an MPI ``Dummy``
            # declaring a process grid) carries the node's side effect, which the access node stands for.
            if (
                state.in_degree(node) > 0
                and state.out_degree(node) == 0
                and type(sdfg.arrays[node.data]) in (data.Array, data.Scalar)
                and all(
                    e.data.is_empty() and isinstance(e.src, (nodes.AccessNode, nodes.ExitNode))
                    for e in state.in_edges(node)
                )
            ):
                return True

            desc = sdfg.arrays[node.data]

            # If data descriptor is global, it cannot be removed
            if not desc.transient:
                return False

            # If access node is persistent, mark as dead only if self.remove_persistent_memory is set
            if not self.remove_persistent_memory:
                if desc.lifetime in (dtypes.AllocationLifetime.Persistent, dtypes.AllocationLifetime.External):
                    return False

            # If data will be used later, cannot remove
            if node.data not in no_longer_used:
                return False

            # Check incoming edges
            for e in state.in_edges(node):
                # A reference set should not be removed
                if e.dst_conn == "set":
                    return False

                for l in state.memlet_tree(e).leaves():
                    # If data is connected to a side-effect tasklet/library node, cannot remove
                    if isinstance(l.src, nodes.CodeNode) and l.src.has_side_effects(sdfg):
                        return False

                    # If data is connected to a tasklet through a pointer and more than 1 element is accessed,
                    # we cannot eliminate the connector, as it may require dataflow analysis inside the tasklet.
                    # TODO(later): We should consider lifting that restriction, but it requires more complex analysis
                    # and more concrete semantics of tasklets and their connectors.
                    if isinstance(l.src, nodes.Tasklet):
                        ctype = infer_types.infer_out_connector_type(sdfg, state, l.src, l.src_conn)
                        if isinstance(ctype, dtypes.pointer):
                            is_larger = False
                            try:
                                is_larger = bool(l.data.volume > 1)
                            except (TypeError, ValueError):  # a symbolic volume that may be 1 or larger
                                is_larger = True
                            if is_larger:
                                return False

                    # If data is connected to a nested SDFG or library node as an input/output, do not remove
                    if isinstance(l.src, (nodes.NestedSDFG, nodes.LibraryNode)) and any(
                        ie.data.data == node.data for ie in state.in_edges(l.src)
                    ):
                        return False

            # Same-data access nodes exchange values through the DESCRIPTOR, not an edge, so
            # out-edges alone cannot decide deadness: only a proven full overwrite hides this write.
            if node.data in access_set[0]:
                readers = [
                    o
                    for o in state.data_nodes()
                    if o is not node
                    and o.data == node.data
                    and o not in dead_nodes
                    and any(not e.data.is_empty() for e in state.out_edges(o))
                    and not any(ap.writes_whole_array(state, e, desc) for e in state.in_edges(o))
                ]
                # A reader upstream of a write runs BEFORE it and cannot observe it. Merged access nodes take writes
                # from different times, so the reader has to be upstream of every one of them: a zero fill and the
                # later result share a node while a fold onto another node of the container starts from the fill.
                if readers:
                    writers = [e.src for e in state.in_edges(node) if not e.data.is_empty()]
                    before_all = (
                        set.intersection(*({w, *sdutil.find_upstream_nodes(w, state)} for w in writers))
                        if writers
                        else sdutil.find_upstream_nodes(node, state)
                    )
                    if any(r not in before_all for r in readers):
                        return False

            # If it is a stream and is read somewhere in the state, it may be popped after pushing
            if isinstance(desc, data.Stream) and node.data in access_set[0]:
                return False

            # If it is a reference, it may point to other data containers,
            # be conservative for now
            if isinstance(desc, data.Reference):
                return False

        # Any other case can be marked as dead
        return True
