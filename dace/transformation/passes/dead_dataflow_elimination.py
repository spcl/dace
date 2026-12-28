# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.

import ast
import functools
from collections import defaultdict
from collections.abc import Callable
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import Any

from dace import SDFG, Memlet, SDFGState, data, dtypes, properties
from dace.frontend.python import astutils
from dace.sdfg import infer_types, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.analysis import cfg
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, ControlFlowRegion
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes import analysis as ap

PROTECTED_NAMES = {"__pystate"}  #: A set of names that are not allowed to be erased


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

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Memlets | ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        # If dataflow or states changed, new dead code may be exposed
        return modified & (ppl.Modifies.Nodes | ppl.Modifies.Memlets | ppl.Modifies.Descriptors | ppl.Modifies.CFG)

    def depends_on(self) -> list[type[ppl.Pass]]:
        return [ap.ControlFlowBlockReachability, ap.FindDataReaders]

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[int, dict[SDFGState, set]] | None:
        # Data that was read by the removed dataflow may not be used anymore either. States are traversed backwards, but
        # in a loop, its writes can be in a state that was already visited (or in the same state).
        # The pass may remove nested SDFGs, which changes the IDs of regions, so results are found by region until the end.
        reachable = pipeline_results[ap.ControlFlowBlockReachability.__name__]
        regions = list(sdfg.all_control_flow_regions(recursive=True))
        self._reachable = {region: reachable[region.cfg_id] for region in regions if region.cfg_id in reachable}
        self._states_to_visit: set[SDFGState] | None = None  # None means all states
        self._writers: dict[tuple[SDFG, str], set[SDFGState]] = defaultdict(set)
        result: dict[ControlFlowRegion, dict[SDFGState, set]] = {}
        while self._states_to_visit is None or self._states_to_visit:
            self._unread: set[tuple[SDFG, str]] = set()
            for region in sdfg.all_control_flow_regions(recursive=True):
                if isinstance(region, ConditionalBlock):
                    continue
                for state, dead_nodes in (self.apply(region, pipeline_results) or {}).items():
                    result.setdefault(region, defaultdict(set))[state] |= dead_nodes
            self._states_to_visit = {state for key in self._unread for state in self._writers[key]}
        return {region.cfg_id: removed for region, removed in result.items()} or None

    def apply(self, region, pipeline_results):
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
        #  * Blocks that read each data descriptor
        sdfg = region if isinstance(region, SDFG) else region.sdfg
        reachable: dict[ControlFlowBlock, set[ControlFlowBlock]] = self._reachable[region]
        readers: dict[str, set[ControlFlowBlock]] = pipeline_results[ap.FindDataReaders.__name__][sdfg]
        if self._states_to_visit is not None and self._states_to_visit.isdisjoint(region.nodes()):
            return None
        result: dict[SDFGState, set[str]] = defaultdict(set)

        # Traverse region backwards
        try:
            state_order: list[SDFGState] = list(
                cfg.blockorder_topological_sort(region, recursive=False, ignore_nonstate_blocks=True)
            )
        except KeyError:
            return None
        for state in reversed(state_order):
            if self._states_to_visit is not None and state not in self._states_to_visit:
                continue

            #############################################
            # Analysis
            #############################################

            # Compute states where memory will no longer be read
            writes = {node.data for node in state.data_nodes() if state.in_degree(node) > 0}
            for name in writes:
                self._writers[sdfg, name].add(state)
            descendants = reachable[state]
            no_longer_used: set[str] = {
                name for name in writes if not any(block in descendants for block in readers.get(name, ()))
            }
            read_in_state = {name for name in writes if state in readers.get(name, ())}

            # Compute dead nodes, in the order in which they are found
            found: dict[nodes.Node, None] = {}

            # Many paths can start at the same code node, whose code does not change until all dead nodes are found
            @functools.cache
            def has_side_effects(node: nodes.CodeNode) -> bool:
                return node.has_side_effects(sdfg)

            # Propagate deadness backwards within a state
            for node in sdutil.dfs_topological_sort(state, reverse=True):
                if self._is_node_dead(node, sdfg, state, found.keys(), no_longer_used, read_in_state, has_side_effects):
                    found[node] = None
            dead_nodes = list(found)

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

            if not dead_nodes:
                continue

            reads_before = {node.data for node in state.data_nodes() if ap.is_read(state, node)}

            # Remove nodes while preserving scopes
            scopes_to_reconnect: set[nodes.Node] = set()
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

            #############################################
            # Removal
            #############################################
            predecessor_nsdfgs: dict[nodes.NestedSDFG, set[str]] = defaultdict(set)
            for node in dead_nodes:
                # Remove memlet paths and connectors pertaining to dead nodes
                try:
                    for e in state.in_edges(node):
                        mtree = state.memlet_tree(e)
                        for leaf in mtree.leaves():
                            # Keep track of predecessors of removed nodes for connector pruning
                            if isinstance(leaf.src, nodes.NestedSDFG):
                                if not leaf.data.is_empty():
                                    predecessor_nsdfgs[leaf.src].add(leaf.src_conn)

                            # Pruning connectors on tasklets sometimes needs to change their code
                            elif isinstance(leaf.src, nodes.Tasklet):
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
                                        ast_find = astutils.ASTFindReplace(repldict={}, trigger_names={leaf.src_conn})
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

                    # Remove the node itself as necessary
                    state.remove_node(node)
                except KeyError:  # Node already removed
                    continue

            result[state].update(dead_nodes)

            # Remove isolated access nodes after elimination
            access_nodes = set(state.data_nodes())
            for node in access_nodes:
                if state.degree(node) == 0:
                    state.remove_node(node)
                    result[state].add(node)

            # Prune now-dead connectors
            for node, dead_conns in predecessor_nsdfgs.items():
                for conn in dead_conns:
                    # If removed connector belonged to a nested SDFG, and no other input connector shares name,
                    # make nested data transient (dead dataflow elimination would remove internally as necessary)
                    if conn not in node.in_connectors:
                        node.sdfg.arrays[conn].transient = True
                        self._unread.add((node.sdfg, conn))

            # Update the readers for the other states. An inter-state edge that reads the data still counts as a reader
            # at its other end, which every state that reaches this one reaches as well.
            reads_after = {node.data for node in state.data_nodes() if ap.is_read(state, node)}
            for name in reads_before - reads_after:
                readers[name].discard(state)
                self._unread.add((sdfg, name))

        return result or None

    def report(self, pass_retval: dict[int, dict[SDFGState, set]]) -> str:
        removed = {state: dead_nodes for region in pass_retval.values() for state, dead_nodes in region.items()}
        n = sum(len(v) for v in removed.values())
        return f"Eliminated {n} nodes in {len(removed)} states: {removed}"

    def _is_node_dead(
        self,
        node: nodes.Node,
        sdfg: SDFG,
        state: SDFGState,
        dead_nodes: AbstractSet[nodes.Node],
        no_longer_used: set[str],
        read_in_state: set[str],
        has_side_effects: Callable[[nodes.CodeNode], bool],
    ) -> bool:
        # Conditions for dead node:
        # * All successors are dead
        # * Access node that can no longer be read
        #   * Sub-case: Persistent allocation lifetime may block this, if configured
        # * Dead tasklets may not contain any callbacks
        # * Library nodes being dead depend on configuration (and side-effects)

        # Check that all successors are dead
        live_edges = [e for e in state.out_edges(node) if e.dst not in dead_nodes]
        if live_edges:
            # An empty memlet from data to a scope exit does not read the data, but only keeps the node in the scope
            if not isinstance(node, nodes.AccessNode) or any(
                not isinstance(e.dst, nodes.ExitNode) or not e.data.is_empty() for e in live_edges
            ):
                return False
            # Other nodes of the same data may read it
            if any(
                other is not node and other.root_data == node.root_data and state.out_degree(other) > 0
                for other in state.data_nodes()
            ):
                return False

        # Determine on a case-by-case basis
        if isinstance(node, nodes.LibraryNode):
            # Library nodes must not have any side effects to be considered dead
            if self.skip_library_nodes:
                return False
            return not has_side_effects(node)
        elif isinstance(node, nodes.Tasklet):
            # If a tasklet has any callbacks, mark as "live" due to potential side effects
            return not has_side_effects(node)

        elif isinstance(node, nodes.AccessNode):
            # Search for names that are disallowed to remove
            if node.data in PROTECTED_NAMES:
                return False

            desc = sdfg.arrays[node.data]

            # If data descriptor is global, it cannot be removed
            if not desc.transient:
                return False

            # If access node is persistent, mark as dead only if self.remove_persistent_memory is set
            if not self.remove_persistent_memory:
                if desc.lifetime.outlives_call:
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
                    if isinstance(l.src, nodes.CodeNode) and has_side_effects(l.src):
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
                                is_larger = l.data.volume > 1
                            except ValueError:
                                is_larger = True
                            if is_larger:
                                return False

                    # If data is connected to a nested SDFG or library node as an input/output, do not remove
                    if isinstance(l.src, (nodes.NestedSDFG, nodes.LibraryNode)) and any(
                        ie.data.data == node.data for ie in state.in_edges(l.src)
                    ):
                        return False

            # If it is a stream and is read somewhere in the state, it may be popped after pushing
            if isinstance(desc, data.Stream) and node.data in read_in_state:
                return False

            # If it is a reference, it may point to other data containers,
            # be conservative for now
            if isinstance(desc, data.Reference):
                return False

        # Any other case can be marked as dead
        return True
