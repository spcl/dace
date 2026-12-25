# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import re

from ordered_set import OrderedSet

from dace import SDFG, SDFGState, dtypes, properties, symbolic
from dace.memlet import Memlet
from dace.sdfg import nodes, utils
from dace.sdfg.analysis import cfg
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.node_order import orders_a_removal_loses
from dace.transformation import helpers
from dace.transformation import transformation as pm


def connectors_used_by_dataflow(nsdfg: nodes.NestedSDFG) -> bool:
    """Whether ``SDFGState.read_and_write_sets``' access-node test already reads every input and writes every output."""
    inputs = nsdfg.in_connectors
    outputs = nsdfg.out_connectors
    read: OrderedSet[str] = OrderedSet()
    written: OrderedSet[str] = OrderedSet()
    for inner_state in nsdfg.sdfg.states():
        for node in inner_state.data_nodes():
            name = node.data
            if name in inputs and name not in read and any(not e.data.is_empty() for e in inner_state.out_edges(node)):
                read.add(name)
            if (
                name in outputs
                and name not in written
                and any(not e.data.is_empty() for e in inner_state.in_edges(node))
            ):
                written.add(name)
            if len(read) == len(inputs) and len(written) == len(outputs):
                return True
    return len(read) == len(inputs) and len(written) == len(outputs)


@properties.make_properties
class PruneConnectors(pm.SingleStateTransformation):
    """
    Removes unused connectors from nested SDFGs, as well as their memlets in the outer scope.

    The transformation will not apply if this would remove all inputs and outputs.
    """

    nsdfg = pm.PatternNode(nodes.NestedSDFG)

    @classmethod
    def expressions(cls):
        return [utils.node_path_graph(cls.nsdfg)]

    def can_be_applied(self, graph: SDFGState, expr_index: int, sdfg: SDFG, permissive: bool = False) -> bool:
        # Exact refusal before the full read/write sets, which every probe of every sweep would rebuild.
        if connectors_used_by_dataflow(self.nsdfg):
            return False

        prune_in, prune_out, _ = self._get_prune_sets(graph)
        if not prune_in and not prune_out:
            return False

        # If the nested SDFG at global scope we must check if we can isolate it.
        if graph.scope_dict()[self.nsdfg] is None:
            if not helpers.isolate_nested_sdfg(state=graph, nsdfg_node=self.nsdfg, test_if_applicable=True):
                return False

        return True

    def _get_prune_sets(self, state: SDFGState) -> tuple[set[str], set[str], set[str]]:
        """Computes the set of the input and output connectors that can be removed.

        Returns:
            A tuple of the input connectors that can be removed, the output connectors that can be
            removed, and every data name the nested SDFG's dataflow reads or writes. ``apply`` needs that
            union too, and returning it reuses the whole-body walk this method already performs.
        """
        nsdfg = self.nsdfg

        # From the input connectors (i.e. data container on the inside) remove
        #  all those that are not used for reading and from the output containers
        #  remove those that are not used fro reading.
        # NOTE: If a data container is used for reading and writing then only the
        #  output connector is retained, except the output is a WCR, then the input
        #  is also retained.
        read_set, write_set = nsdfg.sdfg.read_and_write_sets()
        all_data_used = read_set | write_set
        prune_in = nsdfg.in_connectors.keys() - read_set
        prune_out = nsdfg.out_connectors.keys() - write_set

        for e in state.out_edges(nsdfg):
            if e.data.wcr is not None and e.src_conn in prune_in:
                prune_in.remove(e.src_conn)

        # Same rule one level in. A WCR write IS an implicit read of its destination
        # (``a (CR: Sum)= x`` reads ``a``), but ``read_and_write_sets`` is pure dataflow and
        # reports the container write-only, so the accumulator lands in ``prune_in``. The loop
        # above only sees a WCR left on the OUTER boundary edge; a body that materialises the
        # read-modify-write on an INNER edge (tsvc ``vpv``: ``b[i] -> tasklet -> a[i] (CR: Sum)``
        # inside the map-body NestedSDFG) carries no outer WCR at all, and pruning ``a``'s input
        # silently drops the accumulated value -- ``a[i] += b[i]`` degrades to ``a[i] = b[i]``.
        if prune_in:
            for inner_state in nsdfg.sdfg.states():
                for e in inner_state.edges():
                    if e.data is not None and e.data.wcr is not None:
                        prune_in.discard(e.data.data)

        # A container can also be live SYMBOLICALLY rather than as dataflow: as an index inside a
        # memlet subset (tsvc_2_5 gather ``src[__tmp_r]``), inside a NODE (a tasklet whose code names
        # the container after an interstate assignment was folded into it -- ``__out = tmp1 * tmp2``
        # for an integer explicit-map elementwise kernel -- or a deeper NestedSDFG reading it), or in
        # an interstate-edge condition or assignment. ``read_and_write_sets`` records only the
        # container a memlet NAMES, never the symbols in its SUBSET or in node properties, so none of
        # these reaches it -- and ``SDFG.free_symbols`` does not catch it either, because while the
        # connector still exists the name is a DESCRIPTOR, not a symbol. It only turns into a free
        # symbol once ``apply`` removes the data, which is exactly the "Missing symbols on nested
        # SDFG" the validator then raises (nodes.py:809).
        if prune_in or prune_out:
            symbolic_uses: set[str] = set()
            for inner_state in nsdfg.sdfg.states():
                for e in inner_state.edges():
                    if e.data is not None:
                        # ``free_symbols`` leaves out a Subscript's container (``src`` in ``dst[src[i]]``); QE
                        # vexx_bp_k_gpu lost ``all_start`` from ``rhoc_d[.., jbnd - Max(.., all_start[wegrp])]``.
                        symbolic_uses |= {str(s) for s in e.data.free_symbols} | e.data.subset_containers()
                for n in inner_state.nodes():
                    symbolic_uses |= {str(s) for s in n.free_symbols}
                    # An access node only ordering others through empty memlets names its container without
                    # reading or writing it; the container cannot be removed under it
                    if isinstance(n, nodes.AccessNode) and n.data not in all_data_used:
                        symbolic_uses.add(n.data)
            for e in nsdfg.sdfg.all_interstate_edges():
                symbolic_uses |= {str(s) for s in e.data.free_symbols}
            prune_in -= symbolic_uses
            prune_out -= symbolic_uses

        return prune_in, prune_out, all_data_used

    def apply(self, state: SDFGState, sdfg: SDFG):
        nsdfg = self.nsdfg

        # Determine which connectors can be removed. The call also returns ``all_data_used``, the read/write
        # union it already computed, so the nested SDFG's body needs no second ``read_and_write_sets()`` walk.
        # Nothing between here and its use mutates ``nsdfg.sdfg``.
        prune_in, prune_out, all_data_used = self._get_prune_sets(state)

        # If the nested SDFG is at global scope, check if it can be isolated.
        scope = state.scope_dict()[nsdfg]
        if scope is None:
            _, nsdfg_state, _ = helpers.isolate_nested_sdfg(state=state, nsdfg_node=nsdfg)
        else:
            nsdfg_state = state

        # Read before the pruning: a node it leaves without input breaks the scope dictionary
        exit_node = nsdfg_state.exit_node(scope) if scope is not None else None

        # The access nodes outside, by the edge that ties them to the scope: with a pruned path goes its order
        entering = [
            path[0]
            for conn in prune_in
            for e in nsdfg_state.in_edges_by_connector(nsdfg, conn)
            for path in [nsdfg_state.memlet_path(e)]
            if isinstance(path[0].src, nodes.AccessNode)
        ]
        leaving = [
            path[-1]
            for conn in prune_out
            for e in nsdfg_state.out_edges_by_connector(nsdfg, conn)
            for path in [self.path_out_of_scope(nsdfg_state, e, exit_node)]
            if isinstance(path[-1].dst, nodes.AccessNode)
        ]

        # An access node inside the scope whose only reader goes would end inside it
        read = (
            [e.src for conn in prune_in for e in nsdfg_state.in_edges_by_connector(nsdfg, conn)]
            if scope is not None
            else []
        )
        for conn in prune_in:
            for e in nsdfg_state.in_edges_by_connector(nsdfg, conn):
                nsdfg_state.remove_memlet_path(e, remove_orphans=True)
        for node in read:
            if (
                isinstance(node, nodes.AccessNode)
                and node in nsdfg_state.nodes()
                and nsdfg_state.out_degree(node) == 0
                and nsdfg_state.in_degree(node) > 0
            ):
                nsdfg_state.add_nedge(node, exit_node, Memlet())

        # The node's only tie to its scope may be the edge just removed
        if scope is not None and nsdfg_state.in_degree(nsdfg) == 0:
            nsdfg_state.add_nedge(scope, nsdfg, Memlet())

        written: list[nodes.AccessNode] = []
        for conn in prune_out:
            for e in nsdfg_state.out_edges_by_connector(nsdfg, conn):
                if isinstance(e.dst, nodes.AccessNode):
                    written.append(e.dst)
                nsdfg_state.remove_memlet_path(e, remove_orphans=True)
        if scope is not None:
            for node in written:
                self._settle_unwritten_node(nsdfg_state, node, scope, exit_node)
        self.keep_order(nsdfg_state, entering, leaving)

        for conn in prune_in:
            if conn in nsdfg.sdfg.arrays and conn not in all_data_used:
                # If the data is now unused, we can purge it from the SDFG
                nsdfg.sdfg.remove_data(conn)
        for conn in prune_out:
            if conn in nsdfg.sdfg.arrays and conn not in all_data_used:
                # If the data is now unused, we can purge it from the SDFG
                nsdfg.sdfg.remove_data(conn)

    @staticmethod
    def path_out_of_scope(
        state: SDFGState, edge: MultiConnectorEdge[Memlet], exit_node: nodes.ExitNode | None
    ) -> list[MultiConnectorEdge[Memlet]]:
        """The memlet path of ``edge``, continued through an access node in the scope that only hands the container on
        to ``exit_node``."""
        path = state.memlet_path(edge)
        node = path[-1].dst
        while exit_node is not None and isinstance(node, nodes.AccessNode):
            onward = state.out_edges(node)
            if not onward or any(e.dst is not exit_node or e.data.is_empty() for e in onward):
                break
            path = state.memlet_path(onward[0])
            node = path[-1].dst
        return path

    @staticmethod
    def keep_order(
        state: SDFGState, entering: list[MultiConnectorEdge[Memlet]], leaving: list[MultiConnectorEdge[Memlet]]
    ) -> None:
        """Keep the order that pruned paths gave with empty memlets.

        A container that passes through a scope unwritten still orders what comes after the scope behind its earlier
        writer: ``fill -> m -> map -> m -> fold``. Without the edges ``fill`` and ``fold`` may run in either order. An
        input nothing reads orders the scope as well: what comes before its node may read what the scope writes.

        :param state: The state holding the nested SDFG.
        :param entering: The first edges of the pruned input paths.
        :param leaving: The last edges of the pruned output paths.
        """
        for edge in leaving:
            node = edge.dst
            if node in state.nodes() and edge.src in state.nodes() and state.out_degree(node) > 0:
                if not state.edges_between(edge.src, node):
                    state.add_nedge(edge.src, node, Memlet())
        for edge in entering:
            node, scope = edge.src, edge.dst
            if node not in state.nodes() or state.in_degree(node) == 0 or state.edges_between(node, scope):
                continue
            pruned = state.add_tasklet("pruned_path", {}, {}, "")
            state.add_order(node, pruned)
            state.add_order(pruned, scope)
            lost = orders_a_removal_loses(state, {pruned}, [(node, scope)])
            state.detach_node(pruned)
            if lost:
                state.add_order(node, scope)

    @staticmethod
    def _settle_unwritten_node(
        state: SDFGState, node: nodes.AccessNode, scope: nodes.EntryNode, exit_node: nodes.ExitNode
    ) -> None:
        """Keep ``node``, an access node inside ``scope`` that a pruned output wrote, inside its scope.

        The body never wrote the pruned output, so the node holds the container's current value. If the node only
        wrote that value back through the scope's exit, the write-back changes nothing and goes with the node.
        Otherwise the scope still reads the node, which an empty memlet from ``scope`` keeps inside the scope.

        :param state: The state holding the nested SDFG.
        :param node: An access node the pruned output fed.
        :param scope: The entry of the scope around the nested SDFG.
        :param exit_node: The exit of ``scope``.
        """
        if node not in state.nodes() or state.in_degree(node) > 0:
            return
        if all(e.dst is exit_node for e in state.out_edges(node)):
            for e in list(state.out_edges(node)):
                state.remove_memlet_path(e, remove_orphans=True)
            if node in state.nodes() and state.degree(node) == 0:
                state.remove_node(node)
        else:
            state.add_nedge(scope, node, Memlet())


class PruneSymbols(pm.SingleStateTransformation):
    """
    Removes unused symbol mappings from nested SDFGs, as well as internal
    symbols if necessary.
    """

    nsdfg = pm.PatternNode(nodes.NestedSDFG)

    @classmethod
    def expressions(cls):
        return [utils.node_path_graph(cls.nsdfg)]

    @staticmethod
    def _candidates(nsdfg: nodes.NestedSDFG) -> set[str]:
        candidates = set(nsdfg.symbol_mapping.keys())
        if len(candidates) == 0:
            return set()

        for desc in nsdfg.sdfg.arrays.values():
            candidates -= set(map(str, desc.free_symbols))

        ignore = set()
        for nstate in cfg.blockorder_topological_sort(nsdfg.sdfg):
            state_syms = nstate.free_symbols

            # Try to be conservative with C++ tasklets
            for node in nstate.nodes():
                if isinstance(node, nodes.Tasklet) and node.language is dtypes.Language.CPP:
                    for candidate in candidates:
                        if re.findall(rf"\b{re.escape(candidate)}\b", node.code.as_string):
                            state_syms.add(candidate)

            # Any symbol used in this state is considered used
            candidates -= state_syms - ignore
            if len(candidates) == 0:
                return set()

            # Any symbol that is set in all outgoing edges is ignored from
            # this point
            local_ignore = None
            for e in nstate.parent_graph.out_edges(nstate):
                # Look for symbols in condition
                candidates -= set(map(str, symbolic.symbols_in_ast(e.data.condition.code[0]))) - ignore

                for assign in e.data.assignments.values():
                    candidates -= (symbolic.free_symbols_and_functions(assign) | symbolic.arrays(assign)) - ignore

                if local_ignore is None:
                    local_ignore = set(e.data.assignments.keys())
                else:
                    local_ignore &= e.data.assignments.keys()
            if local_ignore is not None:
                ignore |= local_ignore

        return candidates

    def _find_symbols_that_can_not_be_removed(self, sdfg: SDFG) -> set[str]:
        """Find the set of symbols that can not be removed."""

        # The implementation of this function is based upon `dace.transformation.helpers.is_symbol_unused()`.
        #  However, instead of scanning the SDFG for every symbol, this function scans the SDFG
        #  once and then returns the collected set.
        # TODO: Investigate if this function can be replaced by a call to `used_symbols()`.
        #   See https://github.com/spcl/dace/pull/2080#discussion_r2226418881
        unremovable_symbols: set[str] = set()

        for desc in sdfg.arrays.values():
            unremovable_symbols.update(map(str, desc.free_symbols))
        for state in sdfg.states():
            unremovable_symbols.update(state.free_symbols)
        for e in sdfg.all_interstate_edges():
            unremovable_symbols.update(e.data.free_symbols)
        return unremovable_symbols

    def can_be_applied(self, graph: SDFGState, expr_index: int, sdfg: SDFG, permissive: bool = False) -> bool:

        nsdfg: nodes.NestedSDFG = self.nsdfg
        if len(PruneSymbols._candidates(nsdfg)) > 0:
            return True

        return False

    def apply(self, graph: SDFGState, sdfg: SDFG):
        nsdfg = self.nsdfg
        candidates = PruneSymbols._candidates(nsdfg)
        unremovable_symbols = self._find_symbols_that_can_not_be_removed(nsdfg.sdfg)

        for candidate in candidates:
            del nsdfg.symbol_mapping[candidate]

            # If not used in SDFG, remove from symbols as well
            if candidate not in unremovable_symbols:
                nsdfg.sdfg.remove_symbol(candidate)
