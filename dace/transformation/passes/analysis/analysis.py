# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later

import itertools
from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import sympy
from ordered_set import OrderedSet

from dace import SDFG, InterstateEdge, Memlet, SDFGState, dtypes, properties, symbolic
from dace import data as dt
from dace import graphlib as nx
from dace.sdfg import nodes as nd
from dace.sdfg import utils as sdutil
from dace.sdfg.analysis import cfg as cfg_analysis
from dace.sdfg.graph import Edge
from dace.sdfg.propagation import align_memlet, propagate_memlet
from dace.sdfg.sdfg import memoize_facts
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    BreakBlock,
    ConditionalBlock,
    ContinueBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    ReturnBlock,
)
from dace.sdfg.utils import data_in_edges, data_out_edges
from dace.subsets import Range
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.analysis import loop_analysis, reachability

WriteScopeDict = dict[
    str,
    dict[
        tuple[SDFGState, nd.AccessNode] | None,
        set[
            tuple[SDFGState, nd.AccessNode]
            | tuple[ControlFlowBlock, InterstateEdge]
            | tuple[ConditionalBlock, ConditionalBlock]
        ],
    ],
]
SymbolScopeDict = dict[str, dict[Edge[InterstateEdge], set[Edge[InterstateEdge] | ControlFlowBlock]]]


@properties.make_properties
class StateReachability(ppl.Pass):
    """
    Evaluates state reachability (which other states can be executed after each state).
    """

    CATEGORY: str = "Analysis"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nothing

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        # If anything was modified, reapply
        return modified & ppl.Modifies.CFG

    def depends_on(self):
        return [ControlFlowBlockReachability]

    def apply_pass(
        self, top_sdfg: SDFG, pipeline_res: dict[str, Any]
    ) -> dict[int, dict[SDFGState, OrderedSet[SDFGState]]]:
        """
        :return: A dictionary mapping each state to its other reachable states.
        """
        # Ensure control flow block reachability is run if not run within a pipeline.
        if pipeline_res is None or not ControlFlowBlockReachability.__name__ in pipeline_res:
            cf_block_reach_dict = ControlFlowBlockReachability().apply_pass(top_sdfg, {})
        else:
            cf_block_reach_dict = pipeline_res[ControlFlowBlockReachability.__name__]
        reachable: dict[int, dict[SDFGState, OrderedSet[SDFGState]]] = {}
        for sdfg in top_sdfg.all_sdfgs_recursive():
            result: dict[SDFGState, OrderedSet[SDFGState]] = defaultdict(OrderedSet)
            for state in sdfg.states():
                states = reachability.states_only(cf_block_reach_dict[state.parent_graph.cfg_id][state])
                if states is not None:
                    result[state] = states
            reachable[sdfg.cfg_id] = result
        return reachable


@lru_cache(maxsize=4096, typed=True)
def names_read_by_text(text: str) -> frozenset[str]:
    """``symbolic.free_symbols_and_functions(text) | symbolic.arrays(text)``, parsed once per distinct text.

    The access-set analysis asks this of every loop bound and branch condition on every run, and the same few
    strings recur across runs and across cloned loops. Names only, so no sympy object is cached."""
    return frozenset(symbolic.free_symbols_and_functions(text) | symbolic.arrays(text))


class StatePositions:
    """``(state.parent_graph.cfg_id, state.block_id)`` answered from index maps built once per region."""

    __slots__ = ("sdfg", "regions")

    def __init__(self, sdfg: SDFG) -> None:
        self.sdfg = sdfg
        self.regions: dict[ControlFlowRegion, tuple[int, dict[ControlFlowBlock, int]]] = {}

    def key(self, state: ControlFlowBlock) -> tuple[int, int]:
        parent = state.parent_graph
        known = self.regions.get(parent)
        if known is None:
            known = (parent.cfg_id, {block: index for index, block in enumerate(parent.nodes())})
            self.regions[parent] = known
        return known[0], known[1][state]


@properties.make_properties
class ControlFlowBlockReachability(ppl.Pass):
    """
    Evaluates control flow block reachability (which control flow block can be executed after each control flow block)

    Each reach set is a :class:`~dace.transformation.passes.analysis.reachability.ReachSet`: ``in`` and ``len`` are
    answered from a bitset, and the items are laid out in their insertion order only when first iterated.
    """

    CATEGORY: str = "Analysis"

    contain_to_single_level = properties.Property(dtype=bool, default=False, category="Parameters")

    def __init__(self, contain_to_single_level: bool = False) -> None:
        super().__init__()

        self.contain_to_single_level = contain_to_single_level

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nothing

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified & ppl.Modifies.CFG

    def apply_pass(self, top_sdfg: SDFG, _) -> dict[int, dict[ControlFlowBlock, OrderedSet[ControlFlowBlock]]]:
        """
        :return: For each control flow region, a dictionary mapping each control flow block to its other reachable
                 control flow blocks.
        """
        # Rebuilding the list of the whole tree for each nested SDFG is quadratic
        tree, cfg_list = list(top_sdfg.all_control_flow_regions(recursive=True)), top_sdfg.cfg_list
        if not {id(cfg) for cfg in tree} <= {id(cfg) for cfg in cfg_list}:
            cfg_list = top_sdfg.reset_cfg_list()
        sdfgs = [cfg for cfg in tree if isinstance(cfg, SDFG)]
        blocks = reachability.BlockReachability(sdfgs)
        # ``cfg_id`` is a scan of the list; index it once instead of once per block.
        cfg_ids = {id(cfg): cfg_id for cfg_id, cfg in enumerate(cfg_list)}

        single_level_reachable: dict[int, dict[ControlFlowBlock, OrderedSet[ControlFlowBlock]]] = defaultdict(
            lambda: defaultdict(set)
        )
        for cfg in tree:
            for n, reach in blocks.single_level[cfg].items():
                single_level_reachable[cfg_ids[id(cfg)]][n] = reach

        if self.contain_to_single_level:
            return single_level_reachable

        reachable: dict[int, dict[ControlFlowBlock, OrderedSet[ControlFlowBlock]]] = {}
        for sdfg in sdfgs:
            for cfg in sdfg.all_control_flow_regions():
                result: dict[ControlFlowBlock, OrderedSet[ControlFlowBlock]] = defaultdict(OrderedSet)
                for block in cfg.nodes():
                    single = single_level_reachable[cfg_ids[id(block.parent_graph)]][block]
                    if single or block.parent_graph is not sdfg:
                        result[block] = blocks.full_set(block, single, sdfg)
                reachable[cfg_ids[id(cfg)]] = result
        return reachable


@properties.make_properties
class SymbolAccessSets(ppl.ControlFlowRegionPass):
    """
    Evaluates symbol access sets (which symbols are read/written in each control flow block or interstate edge).
    """

    CATEGORY: str = "Analysis"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nothing

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        # If anything was modified, reapply
        return modified & (ppl.Modifies.States | ppl.Modifies.Edges | ppl.Modifies.Symbols | ppl.Modifies.Nodes)

    def apply(
        self, region: ControlFlowRegion, _
    ) -> dict[ControlFlowBlock | Edge[InterstateEdge], tuple[OrderedSet[str], OrderedSet[str]]]:
        adesc = set(region.sdfg.arrays.keys())
        result: dict[ControlFlowBlock, tuple[OrderedSet[str], OrderedSet[str]]] = {}
        for block in region.nodes():
            # No symbols may be written to inside blocks.
            result[block] = (block.free_symbols, set())
            for oedge in region.out_edges(block):
                edge_readset = oedge.data.read_symbols() - adesc
                edge_writeset = set(oedge.data.assignments.keys())
                result[oedge] = (edge_readset, edge_writeset)
        return result


def has_wcr_in_edge(state: SDFGState, anode: nd.AccessNode) -> bool:
    """Whether ``anode`` is the destination of a conflict-resolved write.

    A WCR edge accumulates INTO its destination, so the destination's prior value is read even with no
    outgoing edge. Degree alone would call such a node write-only and let liveness drop a live accumulator.
    A library node that folds onto its output (:meth:`~dace.sdfg.nodes.LibraryNode.folds_onto_output`: a ``Reduce``
    with no identity, a contraction with a nonzero ``beta``) is the same write before expansion.
    The resolution can also sit inside a ``NestedSDFG`` the write comes out of -- LoopToMap outlines a
    reduction loop's body, leaving ``CR: Sum`` on the inner edge and none on the MapExit path.
    """
    for edge in state.in_edges(anode):
        if edge.data is not None and edge.data.wcr is not None:
            return True
        if isinstance(edge.src, nd.LibraryNode) and edge.src.folds_onto_output():
            return True
        if isinstance(edge.src, (nd.ExitNode, nd.NestedSDFG)) and any(
            resolved_at_leaf(leaf) for leaf in state.memlet_tree(edge).leaves()
        ):
            return True
    return False


def resolved_at_leaf(leaf: Edge[Memlet]) -> bool:
    """Whether the innermost edge of a write's memlet path resolves conflicts: on itself, as a library node folding onto
    its output, or in the NestedSDFG it leaves."""
    if leaf.data.wcr is not None:
        return True
    if isinstance(leaf.src, nd.LibraryNode) and leaf.src.folds_onto_output():
        return True
    return isinstance(leaf.src, nd.NestedSDFG) and accumulates_into(leaf.src.sdfg, leaf.src_conn)


def accumulates_into(sdfg: SDFG, name: str) -> bool:
    """Whether some write to ``name`` anywhere in ``sdfg`` is conflict-resolved (see :func:`has_wcr_in_edge`)."""
    return any(
        node.data == name and has_wcr_in_edge(state, node) for state in sdfg.states() for node in state.data_nodes()
    )


@properties.make_properties
class AccessSets(ppl.Pass):
    """
    Evaluates memory access sets (which arrays/data descriptors are read/written in each control flow block).
    """

    CATEGORY: str = "Analysis"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nothing

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        # If access nodes were modified, reapply
        return modified & ppl.Modifies.AccessNodes

    def _get_loop_region_readset(self, loop: LoopRegion, arrays: OrderedSet[str]) -> OrderedSet[str]:
        readset = set()
        exprs = {loop.loop_condition.as_string}
        # Texts, not parsed expressions: ``names_read_by_text`` is a cache keyed on its argument.
        update_text = loop_analysis.assignment_text(loop.update_statement, loop.loop_variable)
        init_text = loop_analysis.assignment_text(loop.init_statement, loop.loop_variable)
        if update_text:
            exprs.add(update_text)
        if init_text:
            exprs.add(init_text)
        for expr in exprs:
            readset |= set(names_read_by_text(expr)) & arrays
        return readset

    def _state_sets(self, state: SDFGState) -> tuple[OrderedSet[str], OrderedSet[str]]:
        readset, writeset = OrderedSet(), OrderedSet()
        for anode in state.data_nodes():
            # Ordering edges transfer nothing: neither read nor written. Must match
            # ``FindAccessNodes``.
            if any(not e.data.is_empty() for e in state.in_edges(anode)):
                writeset.add(anode.data)
                if has_wcr_in_edge(state, anode):
                    readset.add(anode.data)
            if any(not e.data.is_empty() for e in state.out_edges(anode)):
                readset.add(anode.data)
        # A scalar that a nested SDFG's condition reads enters it through the symbol mapping, without a memlet
        for node in state.nodes():
            if isinstance(node, nd.NestedSDFG):
                readset.update(
                    str(s)
                    for value in node.symbol_mapping.values()
                    for s in symbolic.pystr_to_symbolic(value).free_symbols
                    if str(s) in state.sdfg.arrays
                )
        return readset, writeset

    def _collect_sets(
        self,
        region: AbstractControlFlowRegion,
        arrays: OrderedSet[str],
        result: dict[ControlFlowBlock, tuple[OrderedSet[str], OrderedSet[str]]],
    ) -> tuple[OrderedSet[str], OrderedSet[str]]:
        """Fill ``result`` for every block under ``region``; return ``region``'s own data-node sets.

        Rolled up from the children rather than re-walking ``states()`` per level: that walk is
        exactly the children's states in ``nodes()`` order, so same set, same order, one visit per
        state instead of 1+D. A region's own extras land on the stored set only after the rollup.
        """
        raw_read, raw_write = OrderedSet(), OrderedSet()
        for block in region.nodes():
            if isinstance(block, SDFGState):
                readset, writeset = self._state_sets(block)
            elif isinstance(block, AbstractControlFlowRegion):
                readset, writeset = self._collect_sets(block, arrays, result)
            else:
                readset, writeset = OrderedSet(), OrderedSet()
            raw_read |= readset
            raw_write |= writeset

            if isinstance(block, LoopRegion):
                readset |= self._get_loop_region_readset(block, arrays)
            elif isinstance(block, ConditionalBlock):
                for cond, _ in block.branches:
                    if cond is not None:
                        readset |= set(names_read_by_text(cond.as_string)) & arrays
            result[block] = (readset, writeset)
        return raw_read, raw_write

    def apply_pass(self, top_sdfg: SDFG, _) -> dict[ControlFlowBlock, tuple[OrderedSet[str], OrderedSet[str]]]:
        """
        :return: A dictionary mapping each control flow block to a tuple of its (read, written) data descriptors.
        """
        result: dict[ControlFlowBlock, tuple[OrderedSet[str], OrderedSet[str]]] = {}
        for sdfg in top_sdfg.all_sdfgs_recursive():
            arrays: OrderedSet[str] = OrderedSet(sdfg.arrays.keys())
            # Key order is load-bearing (it reaches ``ScalarFission`` through the shadow-scope
            # passes) and the fill below is depth-first, so claim the keys in the old order first.
            for block in sdfg.all_control_flow_blocks():
                result[block] = (OrderedSet(), OrderedSet())
            self._collect_sets(sdfg, arrays, result)

            # Edges that read from arrays add to both ends' access sets
            anames = sdfg.arrays.keys()
            for e in sdfg.all_interstate_edges():
                fsyms = sorted(e.data.free_symbols & anames)
                if fsyms:
                    result[e.src][0].update(fsyms)
                    result[e.dst][0].update(fsyms)
        return result


@properties.make_properties
class FindAccessStates(ppl.Pass):
    """
    For each data descriptor, creates a set of states in which access nodes of that data are used.
    """

    CATEGORY: str = "Analysis"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nothing

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        # If anything was modified, reapply
        return modified & ppl.Modifies.AccessNodes

    def apply_pass(self, top_sdfg: SDFG, _) -> dict[int, dict[str, OrderedSet[SDFGState]]]:
        """
        :return: A dictionary mapping each data descriptor name to states where it can be found in.
        """
        top_result: dict[int, dict[str, OrderedSet[SDFGState]]] = {}

        for sdfg in top_sdfg.all_sdfgs_recursive():
            result: dict[str, OrderedSet[SDFGState]] = defaultdict(OrderedSet)
            for state in sdfg.states():
                for anode in state.data_nodes():
                    result[anode.data].add(state)

            anames = sdfg.arrays.keys()
            # Array reads on edges belong to both endpoint states.
            for e in sdfg.all_interstate_edges():
                fsyms = sorted(e.data.free_symbols & anames)
                for access in fsyms:
                    result[access].update((e.src, e.dst))

            for cfr in sdfg.all_control_flow_regions():
                # Region metadata reads stay live throughout the region.
                cond_data = cfr.used_symbols(all_symbols=True, with_contents=False) & anames
                region_states = set(cfr.states())
                for access in cond_data:
                    result[access].update(region_states)

            top_result[sdfg.cfg_id] = result
        return top_result


@properties.make_properties
class FindSingleUseData(ppl.Pass):
    """
    For each SDFG find all data descriptors that are referenced in exactly one location.

    In addition to the requirement that there exists exactly one AccessNode that
    refers to a data descriptor the following conditions have to be meet as well:
    - The data is not read on an interstate edge.
    - The data is not accessed in the branch condition, loop condition, etc. of
        control flow regions.
    - There must be at least one AccessNode that refers to the data. I.e. if it exists
        inside `SDFG.arrays` but there is no AccessNode, then it is _not_ included.

    It is also important to note that the degree of the AccessNodes are ignored.
    """

    CATEGORY: str = "Analysis"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nothing

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        # Data is counted by its access nodes and its uses on inter-state edges and in control flow conditions
        return bool(modified & (ppl.Modifies.AccessNodes | ppl.Modifies.CFG))

    def apply_pass(self, sdfg: SDFG, _) -> dict[SDFG, OrderedSet[str]]:
        """
        :return: A dictionary mapping SDFGs to a `set` of strings containing the name
            of the data descriptors that are only used once.
        """
        # TODO(pschaad): Should we index on cfg or the SDFG itself.
        exclusive_data: dict[SDFG, OrderedSet[str]] = {}
        for nsdfg in sdfg.all_sdfgs_recursive():
            exclusive_data[nsdfg] = self._find_single_use_data_in_sdfg(nsdfg)
        return exclusive_data

    def _find_single_use_data_in_sdfg(self, sdfg: SDFG) -> OrderedSet[str]:
        """Scans an SDFG and computes the data that is only used once in the SDFG.

        The rules used to classify data descriptors are outlined above. The function
        will not scan nested SDFGs.

        :return: The set of data descriptors that are used once in the SDFG.
        """
        # If we encounter a data descriptor for the first time we immediately
        #  classify it as single use. We will undo this decision as soon as
        #  learn that it is used somewhere else.
        single_use_data: OrderedSet[str] = OrderedSet()
        previously_seen: OrderedSet[str] = OrderedSet()

        for state in sdfg.states():
            for dnode in state.data_nodes():
                data_name: str = dnode.data
                if data_name in single_use_data:
                    single_use_data.discard(data_name)  # Classified too early -> Undo
                elif data_name not in previously_seen:
                    single_use_data.add(data_name)  # Never seen -> Assume single use
                previously_seen.add(data_name)

        # By definition, data that is referenced by interstate edges is not single
        #  use data, also remove it.
        for edge in sdfg.all_interstate_edges():
            single_use_data.difference_update(edge.data.free_symbols)

        # By definition, data that is referenced by the conditions (branching condition,
        #  loop condition, ...) is not single use data, also remove that.
        for cfr in sdfg.all_control_flow_regions():
            single_use_data.difference_update(cfr.used_symbols(all_symbols=True, with_contents=False))

        return single_use_data


@properties.make_properties
class FindAccessNodes(ppl.Pass):
    """
    For each data descriptor, creates a dictionary mapping states to all read and write access nodes with the given
    data descriptor.
    """

    CATEGORY: str = "Analysis"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nothing

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified & ppl.Modifies.AccessNodes

    def apply_pass(
        self, top_sdfg: SDFG, _
    ) -> dict[int, dict[str, dict[SDFGState, tuple[OrderedSet[nd.AccessNode], OrderedSet[nd.AccessNode]]]]]:
        """
        :return: A dictionary mapping each data descriptor name to a dictionary keyed by states with all access nodes
                 that use that data descriptor.
        """
        top_result: dict[int, dict[str, OrderedSet[nd.AccessNode]]] = dict()

        for sdfg in top_sdfg.all_sdfgs_recursive():
            result: dict[str, dict[SDFGState, tuple[OrderedSet[nd.AccessNode], OrderedSet[nd.AccessNode]]]] = (
                defaultdict(lambda: defaultdict(lambda: [OrderedSet(), OrderedSet()]))
            )
            for state in sdfg.states():
                for anode in state.data_nodes():
                    # An EMPTY memlet is an ordering edge, not a transfer: it moves no data, so a node
                    # reached only by such edges is neither read nor written. Classifying by raw degree
                    # reports it as a write, and ``ScalarWriteShadowScopes`` then lists it both as a read
                    # of the real write and as a write scope of its own -- ``ScalarFission`` renames it
                    # twice and versions a later read onto a container nothing ever writes.
                    if any(not e.data.is_empty() for e in state.in_edges(anode)):
                        result[anode.data][state][1].add(anode)
                    if any(not e.data.is_empty() for e in state.out_edges(anode)):
                        result[anode.data][state][0].add(anode)
            top_result[sdfg.cfg_id] = result
        return top_result


@properties.make_properties
class SymbolWriteScopes(ppl.ControlFlowRegionPass):
    """
    For each symbol, create a dictionary mapping each interstate edge writing to that symbol to the set of interstate
    edges and states reading that symbol that are dominated by that write.
    """

    CATEGORY: str = "Analysis"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nothing

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified & (ppl.Modifies.Symbols | ppl.Modifies.CFG | ppl.Modifies.Edges | ppl.Modifies.Nodes)

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return [SymbolAccessSets, ControlFlowBlockReachability]

    def _find_dominating_write(
        self,
        sym: str,
        read: ControlFlowBlock | Edge[InterstateEdge],
        block_idom: dict[ControlFlowBlock, ControlFlowBlock],
    ) -> Edge[InterstateEdge] | None:
        last_block: ControlFlowBlock = read if isinstance(read, ControlFlowBlock) else read.src

        in_edges = last_block.parent_graph.in_edges(last_block)
        deg = len(in_edges)
        if deg == 0:
            return None
        elif deg == 1 and any(sym == k for k in in_edges[0].data.assignments.keys()):
            return in_edges[0]

        write_isedge = None
        n_block = block_idom[last_block] if block_idom[last_block] != last_block else None
        while n_block is not None and write_isedge is None:
            oedges = n_block.parent_graph.out_edges(n_block)
            odeg = len(oedges)
            if odeg == 1:
                if any(sym == k for k in oedges[0].data.assignments.keys()):
                    write_isedge = oedges[0]
            else:
                dom_edge = None
                for cand in oedges:
                    if nx.has_path(n_block.parent_graph.nx, cand.dst, last_block):
                        if dom_edge is not None:
                            dom_edge = None
                            break
                        elif any(sym == k for k in cand.data.assignments.keys()):
                            dom_edge = cand
                write_isedge = dom_edge
            n_block = block_idom[n_block] if block_idom[n_block] != n_block else None
        return write_isedge

    def apply(self, region: ControlFlowRegion, pipeline_results: dict[str, Any]) -> SymbolScopeDict:
        result: SymbolScopeDict = defaultdict(lambda: defaultdict(lambda: OrderedSet()))

        idom = sdutil.immediate_dominators(region.nx, region.start_block)
        all_doms = cfg_analysis.all_dominators(region, idom)

        b_reach: dict[ControlFlowBlock, OrderedSet[ControlFlowBlock]] = pipeline_results[
            ControlFlowBlockReachability.__name__
        ][region.cfg_id]
        symbol_access_sets: dict[ControlFlowBlock | Edge[InterstateEdge], tuple[OrderedSet[str], OrderedSet[str]]] = (
            pipeline_results[SymbolAccessSets.__name__][region.cfg_id]
        )

        for read_loc, (reads, _) in symbol_access_sets.items():
            for sym in reads:
                dominating_write = self._find_dominating_write(sym, read_loc, idom)
                result[sym][dominating_write].add(read_loc)

        # If any write A is dominated by another write B and any reads in B's scope are also reachable by A, then merge
        # A and its scope into B's scope.
        to_remove = set()
        for sym in result.keys():
            for write, accesses in result[sym].items():
                if write is None:
                    continue
                dominators = all_doms[write.dst]
                reach = b_reach[write.dst]
                for dom in dominators:
                    iedges = dom.parent_graph.in_edges(dom)
                    if len(iedges) == 1 and iedges[0] in result[sym]:
                        other_accesses = result[sym][iedges[0]]
                        coarsen = False
                        for a_state_or_edge in other_accesses:
                            # A read location is a block or an interstate edge -- the same union
                            # ``_find_dominating_write`` dispatches on. Testing SDFGState alone sent
                            # every OTHER block kind (a LoopRegion reading a symbol in its bounds, a
                            # ConditionalBlock reading it in a guard) down the edge branch, where it
                            # has no ``.src``: an AttributeError on any explicit-control-flow graph.
                            if isinstance(a_state_or_edge, ControlFlowBlock):
                                if a_state_or_edge in reach:
                                    coarsen = True
                                    break
                            elif a_state_or_edge.src in reach:
                                coarsen = True
                                break
                        if coarsen:
                            other_accesses.update(accesses)
                            other_accesses.add(write)
                            to_remove.add((sym, write))
                            result[sym][write] = OrderedSet()
        for sym, write in to_remove:
            del result[sym][write]

        return result


def enclosing_blocks(block: ControlFlowBlock) -> Iterable[ControlFlowBlock]:
    """``block`` and every control flow region enclosing it, innermost first, stopping at the SDFG.

    The SDFG itself is deliberately excluded: it encloses every block, so including it would make
    any "is this inside a dominator?" test trivially true.

    :param block: The block to walk up from.
    :returns: The chain of blocks, ``block`` first.
    """
    while block is not None and not isinstance(block, SDFG):
        yield block
        block = block.parent_graph


def dominator_intervals(
    region: ControlFlowRegion,
    idom_dict: dict[ControlFlowRegion, dict[ControlFlowBlock, ControlFlowBlock]],
    intervals: dict[ControlFlowRegion, dict[ControlFlowBlock, tuple[int, int]]],
) -> dict[ControlFlowBlock, tuple[int, int]]:
    """Preorder and postorder number of every block of ``region``'s dominator tree, memoized in ``intervals``:
    ``a`` strictly dominates ``b`` iff ``a``'s interval strictly encloses ``b``'s."""
    known = intervals.get(region)
    if known is not None:
        return known
    idom = idom_dict[region]
    children: dict[ControlFlowBlock, list[ControlFlowBlock]] = defaultdict(list)
    roots = []
    for node, parent in idom.items():
        if parent is node:
            roots.append(node)
        else:
            children[parent].append(node)
    # A dominator that is not itself a key is a root, too
    roots.extend(parent for parent in children if parent not in idom)
    pre: dict[ControlFlowBlock, int] = {}
    numbers: dict[ControlFlowBlock, tuple[int, int]] = {}
    counter = 0
    for root in roots:
        stack = [(root, False)]
        while stack:
            node, done = stack.pop()
            if done:
                numbers[node] = (pre[node], counter)
                counter += 1
                continue
            pre[node] = counter
            counter += 1
            stack.append((node, True))
            stack.extend((child, False) for child in children.get(node, ()))
    intervals[region] = numbers
    return numbers


class LevelDominators:
    """The blocks dominating ``block`` across nesting levels, as a membership test: in each enclosing region the
    blocks strictly dominating the ancestor of ``block`` there (a branch of a conditional instead counts itself),
    and every enclosing region, up to ``sdfg``. Strict dominance is two comparisons of dominator-tree intervals."""

    def __init__(
        self,
        sdfg: SDFG,
        block: ControlFlowBlock,
        idom_dict: dict[ControlFlowRegion, dict[ControlFlowBlock, ControlFlowBlock]],
        intervals: dict[ControlFlowRegion, dict[ControlFlowBlock, tuple[int, int]]],
    ) -> None:
        self.idom_dict = idom_dict
        self.intervals = intervals
        self.ancestors: list[ControlFlowBlock] = []
        while block is not sdfg and block is not None:
            self.ancestors.append(block)
            block = block.parent_graph

    def __contains__(self, other: ControlFlowBlock) -> bool:
        for ancestor in self.ancestors:
            region = ancestor.parent_graph
            if other is region:
                return True
            if isinstance(region, ConditionalBlock):
                if other is ancestor:
                    return True
                continue
            if other is ancestor or other.parent_graph is not region:
                continue
            numbers = dominator_intervals(region, self.idom_dict, self.intervals)
            if other in numbers and ancestor in numbers:
                (opre, opost), (apre, apost) = numbers[other], numbers[ancestor]
                if opre < apre and apost < opost:
                    return True
        return False


def dominated_through_region(
    block: ControlFlowBlock, other: ControlFlowBlock, dominators: set[ControlFlowBlock]
) -> bool:
    """Whether ``block``, or a region enclosing it but NOT enclosing ``other``, is in ``dominators``.

    ``dominators`` (the transitive closure built in :func:`ScalarWriteShadowScopes.apply_pass`) relates
    blocks across nesting levels, but it lists a dominating REGION without listing the states inside
    it. A write reported from inside such a region -- which :func:`must_write_state` only ever does
    when the region must-writes -- therefore has to be recognised through its enclosing chain.

    The chain is cut at the first block that also encloses ``other``: a common ancestor is in
    ``dominators`` for every one of its own blocks (``apply_pass`` adds the containing region
    unconditionally), so following the chain past it would report any two siblings as dominating
    each other.

    :param block: The block whose domination of ``other`` is in question.
    :param other: The dominated block.
    :param dominators: The transitive dominator set of ``other``.
    :returns: ``True`` if domination is established.
    """
    # The plain membership test first, so this is a strict SUPERSET of what the coarsening asked
    # before regions could be reported: it can only ever merge more, and merging more is safe.
    if block in dominators:
        return True
    common = {id(b) for b in enclosing_blocks(other)}
    for candidate in enclosing_blocks(block):
        if id(candidate) in common:
            return False
        if candidate in dominators:
            return True
    return False


#: Reachable sets :class:`StateFlow` keeps, one per (source state, avoided state) pair, a byte per flow node each.
#: CloudSC asks ~129k reachability queries in one write-scope analysis.
REACH_MEMO = 1024


class StateFlow:
    """State-level control flow of one SDFG, flattened across regions, for kill-aware reachability.

    Every block gets an entry and an exit node, a loop also a latch (its back edge and its exit), so a
    path is a sequence of executed states. Break, continue and return follow their real edges.
    """

    def __init__(self, sdfg: SDFG) -> None:
        self.succ: dict[tuple[str, int], list[tuple[str, int]]] = defaultdict(list)
        self.states: dict[int, SDFGState] = {}
        #: Node numbers and numbered successor / predecessor lists, built on the first query.
        self.index: dict[tuple[str, int], int] = {}
        self.succ_ids: list[list[int]] = []
        self.pred_ids: list[list[int]] = []
        #: Per chain of consecutive node numbers: its first number, one past its last, the chains it leads to.
        self.chain_start: list[int] = []
        self.chain_end: list[int] = []
        self.chain_next: list[list[int]] = []
        #: The chain of each node number.
        self.chain_of: list[int] = []
        #: Per (source, avoided) node pair, the nodes reached from the source without entering the avoided one.
        self.reached: dict[tuple[int, int], bytearray] = {}
        self.add_region(sdfg)

    def link(self, src: tuple[str, ControlFlowBlock], dst: tuple[str, ControlFlowBlock]) -> None:
        self.succ[(src[0], id(src[1]))].append((dst[0], id(dst[1])))

    def add_region(self, region: ControlFlowRegion) -> None:
        if region.number_of_nodes() == 0:
            self.link(("in", region), ("out", region))
        else:
            self.link(("in", region), ("in", region.start_block))
        exit_node = ("latch", region) if isinstance(region, LoopRegion) else ("out", region)
        if isinstance(region, LoopRegion):
            self.link(("in", region), ("out", region))
            self.link(("latch", region), ("in", region.start_block))
            self.link(("latch", region), ("out", region))
        for edge in region.edges():
            self.link(("out", edge.src), ("in", edge.dst))
        for block in region.nodes():
            if region.out_degree(block) == 0:
                self.link(("out", block), exit_node)
            self.add_block(block)

    def add_block(self, block: ControlFlowBlock) -> None:
        if isinstance(block, SDFGState):
            self.states[id(block)] = block
            self.link(("in", block), ("out", block))
        elif isinstance(block, ConditionalBlock):
            for condition, branch in block.branches:
                self.link(("in", block), ("in", branch))
                self.link(("out", branch), ("out", block))
                self.add_region(branch)
            if all(condition is not None for condition, _ in block.branches):
                self.link(("in", block), ("out", block))
        elif isinstance(block, (BreakBlock, ContinueBlock)):
            loop = block.parent_graph
            while loop is not None and not isinstance(loop, LoopRegion):
                loop = loop.parent_graph
            if loop is not None:
                self.link(("in", block), ("out", loop) if isinstance(block, BreakBlock) else ("latch", loop))
        elif isinstance(block, ControlFlowRegion):
            self.add_region(block)

    def reaches_avoiding(self, src: SDFGState, dst: SDFGState, kills: SDFGState | tuple[SDFGState, ...]) -> bool:
        """Whether ``dst`` can start executing after ``src`` on a path that never runs ``kills`` (one state or several).

        One search per (source, kills) pair answers every target asked about it: a caller asks about one write's
        state, against another write of the container, for each access in that write's scope. A kill's own
        entry counts as reached when the search reaches one of its predecessors."""
        index = self.numbered()
        root, target = index.get(("out", id(src))), index.get(("in", id(dst)))
        if root is None or target is None:
            return False
        if isinstance(kills, SDFGState):
            kills = (kills,)
        blocked = tuple(sorted({index[key] for key in (("in", id(kill)) for kill in kills) if key in index}))
        reached = self.reach_avoiding(root, blocked)
        if target not in blocked:
            return bool(reached[target])
        return root in blocked or any(reached[parent] for parent in self.pred_ids[target])

    def numbered(self) -> dict[tuple[str, int], int]:
        """Number the flow nodes so that every chain (a node whose only predecessor has it as only successor
        continues its predecessor's chain) is a contiguous range: a search then marks a chain in one slice."""
        if not self.index:
            keys: dict[tuple[str, int], None] = {}
            for node, targets in self.succ.items():
                keys[node] = None
                keys.update(dict.fromkeys(targets))
            preds: dict[tuple[str, int], list[tuple[str, int]]] = defaultdict(list)
            for node, targets in self.succ.items():
                for key in targets:
                    preds[key].append(node)

            def continues(key: tuple[str, int]) -> bool:
                parents = preds.get(key, ())
                return len(parents) == 1 and parents[0] != key and len(self.succ.get(parents[0], ())) == 1

            heads = [key for key in keys if not continues(key)]
            # A cycle of continuing nodes has no head: its first node starts it
            for key in itertools.chain(heads, keys):
                if key in self.index:
                    continue
                self.chain_start.append(len(self.index))
                while True:
                    self.chain_of.append(len(self.chain_start) - 1)
                    self.index[key] = len(self.index)
                    targets = self.succ.get(key, ())
                    if len(targets) != 1 or targets[0] in self.index or not continues(targets[0]):
                        break
                    key = targets[0]
                self.chain_end.append(len(self.index))
            self.succ_ids = [[] for _ in self.index]
            self.pred_ids = [[] for _ in self.index]
            for node, targets in self.succ.items():
                number = self.index[node]
                for key in targets:
                    self.succ_ids[number].append(self.index[key])
                    self.pred_ids[self.index[key]].append(number)
            # A chain's successors are chain heads.
            self.chain_next = [[self.chain_of[n] for n in self.succ_ids[end - 1]] for end in self.chain_end]
        return self.index

    def reach_avoiding(self, root: int, blocked: tuple[int, ...]) -> bytearray:
        """The nodes reached from ``root`` without entering any of ``blocked`` (sorted); ``root`` itself is
        reached. Kept for the last :data:`REACH_MEMO` pairs."""
        known = self.reached.get((root, blocked))
        if known is not None:
            return known
        chain_of, chain_start, chain_end, chain_next = self.chain_of, self.chain_start, self.chain_end, self.chain_next
        cuts: dict[int, list[int]] = defaultdict(list)
        for node in blocked:
            cuts[chain_of[node]].append(node)
        ones = b"\x01" * len(chain_of)
        reached = bytearray(len(chain_of))
        reached[root] = 1
        seen = bytearray(len(chain_start))
        stack: list[int] = []

        def walk(chain: int, first: int) -> None:
            """Mark ``chain`` from ``first`` up to its first blocked node; past its end if none."""
            end = chain_end[chain]
            cut = min((node for node in cuts.get(chain, ()) if node >= first), default=None)
            if cut is None:
                reached[first:end] = ones[: end - first]
                stack.extend(chain_next[chain])
            else:
                reached[first:cut] = ones[: cut - first]

        walk(chain_of[root], root + 1)
        while stack:
            chain = stack.pop()
            if not seen[chain]:
                seen[chain] = 1
                walk(chain, chain_start[chain])
        if len(self.reached) >= REACH_MEMO:
            del self.reached[next(iter(self.reached))]
        self.reached[(root, blocked)] = reached
        return reached


def diverting_exit_inside(region: AbstractControlFlowRegion) -> bool:
    """Whether ``region`` contains a ``break`` / ``continue`` / ``return`` block.

    Such a block leaves ``region`` -- or the current iteration of the loop containing it -- from
    the middle, along an edge that the region's own graph does not carry. A write that dominates
    every SINK of that graph can therefore still be skipped, so region-level must-def reasoning
    (:func:`must_write_state`) does not hold. Refusing the whole region is cruder than modelling
    the diverted edges, and costs only a break/continue that is bound to a loop NESTED inside
    ``region`` and hence could not escape it anyway.

    :param region: The region to scan.
    :returns: ``True`` if any early exit is present anywhere inside.
    """
    return any(isinstance(b, (BreakBlock, ContinueBlock, ReturnBlock)) for b in region.all_control_flow_blocks())


def dominator_chain(idom: dict[ControlFlowBlock, ControlFlowBlock], block: ControlFlowBlock) -> list[ControlFlowBlock]:
    """``block`` followed by its immediate dominators up to the graph entry, closest first.

    :param idom: The immediate-dominator map of the graph ``block`` lives in.
    :param block: The block to walk up from.
    :returns: The dominator chain, ``block`` itself first.
    """
    chain: list[ControlFlowBlock] = []
    seen: set[int] = set()
    current = block
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        chain.append(current)
        parent = idom.get(current)
        current = parent if parent is not current else None
    return chain


def region_must_write_state(
    desc: str,
    region: AbstractControlFlowRegion,
    access_sets: dict[ControlFlowBlock, tuple[set[str], set[str]]],
    idom_dict: dict[ControlFlowRegion, dict[ControlFlowBlock, ControlFlowBlock]],
    cache: dict[tuple[str, ControlFlowBlock], SDFGState | None],
) -> SDFGState | None:
    """The region case of :func:`must_write_state`, refusing anything it cannot prove.

    :param desc: The data container name.
    :param region: The candidate region.
    :param access_sets: Per-block ``(read, write)`` sets from :class:`AccessSets`.
    :param idom_dict: Per-region immediate dominators.
    :param cache: The memo threaded through :func:`must_write_state`.
    :returns: The state holding a must-def write, or ``None`` if none is proven.
    """
    # A ConditionalBlock. Even an exhaustive if/else in which EVERY branch writes has no single
    # write node to name, and the result dict keys a scope on exactly one (state, node) pair --
    # reporting one branch's node would let the consumer rename that branch's write and leave its
    # sibling behind. The must-def premise can hold here; the result shape cannot carry it.
    if isinstance(region, ConditionalBlock):
        return None
    # Nothing inside writes it at all. Cheap, and it is what keeps this off the hot path.
    if desc not in access_sets[region][1]:
        return None
    # A break / continue / return can skip a write that dominates every sink of the graph.
    if diverting_exit_inside(region):
        return None
    # A loop that may run zero times defines nothing after itself. ``range(N)`` with a free ``N``
    # is zero-trip for ``N == 0``, and the nonnegative-symbol assumption gives ``N >= 0``, not
    # ``N >= 1``, so the common case is correctly refused.
    if isinstance(region, LoopRegion) and not loop_analysis.loop_provably_at_least_one_iteration(region):
        return None

    # Every path through the region ends in one of its sinks, so a block that must-write and
    # dominates ALL of them is executed on every path. Walk the first sink's dominator chain and
    # take the closest such block -- the 'last' write, matching the intra-state choice elsewhere.
    # A write nested under a further conditional dominates no sink and is thereby refused.
    sinks = [b for b in region.nodes() if region.out_degree(b) == 0]
    if not sinks:
        return None
    chains = [dominator_chain(idom_dict[region], sink) for sink in sinks]
    common = set(chains[0]).intersection(*(set(c) for c in chains[1:]))
    for candidate in chains[0]:
        if candidate in common:
            state = must_write_state(desc, candidate, access_sets, idom_dict, cache)
            if state is not None:
                return state
    return None


def must_write_state(
    desc: str,
    block: ControlFlowBlock,
    access_sets: dict[ControlFlowBlock, tuple[set[str], set[str]]],
    idom_dict: dict[ControlFlowRegion, dict[ControlFlowBlock, ControlFlowBlock]],
    cache: dict[tuple[str, ControlFlowBlock], SDFGState | None],
) -> SDFGState | None:
    """A state inside ``block`` that writes ``desc`` on EVERY path through ``block``, if one exists.

    This is what makes a control flow REGION usable as a dominating write. Dominance alone says
    "``block`` runs before the read"; combined with a must-def inside ``block`` it says "the read
    sees a write from ``block``", which is the premise the whole write-scope result stands on. See
    :func:`region_must_write_state` for what is refused, and note that ``None`` -- "not proven" --
    is always the safe answer.

    :param desc: The data container name.
    :param block: The candidate block.
    :param access_sets: Per-block ``(read, write)`` sets from :class:`AccessSets`.
    :param idom_dict: Per-region immediate dominators.
    :param cache: Memo shared across one pass invocation, keyed by ``(desc, block)``. The block
        itself, not its ``id()``: the memo then holds a reference, so an address cannot be recycled
        by a later allocation and alias a stale entry.
    :returns: The state holding a must-def write, or ``None`` if none is proven.
    """
    key = (desc, block)
    if key in cache:
        return cache[key]
    # Seed pessimistically so a (malformed) cyclic region nesting cannot recurse forever.
    cache[key] = None

    if isinstance(block, SDFGState):
        # A state executes all of its nodes, so any write access node in it is a must-def.
        result = block if desc in access_sets[block][1] else None
    elif isinstance(block, AbstractControlFlowRegion):
        result = region_must_write_state(desc, block, access_sets, idom_dict, cache)
    else:
        result = None  # Break / continue / return blocks hold no dataflow.

    cache[key] = result
    return result


@properties.make_properties
class ScalarWriteShadowScopes(ppl.Pass):
    """
    For each scalar or array of size 1, create a dictionary mapping writes to that data container to the set of reads
    and writes that are dominated by that write.
    """

    CATEGORY: str = "Analysis"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nothing

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        # If anything was modified, reapply
        return modified & ppl.Modifies.States

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return [AccessSets, FindAccessNodes, ControlFlowBlockReachability]

    def shadow_candidates(self, sdfg: SDFG) -> Iterable[str]:
        """The containers of ``sdfg`` whose write scopes this analysis reports.

        Shadowing is decided here by graph dominance alone -- no memlet subset is ever inspected
        (see :func:`_find_dominating_write`). That is exact for a scalar, where any write writes
        all of the container, so "dominating write" and "must-def of the whole container" are the
        same statement. The scalar pass therefore reports every container and leaves the
        size-1 restriction to its consumer. :class:`ArrayWriteShadowScopes` overrides this hook
        because for a larger container the two statements come apart.

        :param sdfg: The SDFG being analyzed.
        :returns: The names of the data containers to compute write scopes for.
        """
        return list(sdfg.arrays.keys())

    @staticmethod
    def _reach_memo(
        state: SDFGState, desc: str, cache: dict[tuple[int, str], dict[nd.AccessNode, set[nd.Node]]] | None
    ) -> dict[nd.AccessNode, set[nd.Node]]:
        """The descendant memo for the write nodes of ``desc`` in ``state``.

        Safe: an analysis pass, and ``cache`` spans one SDFG of one ``apply_pass``, over which no
        node or edge moves.
        """
        return {} if cache is None else cache.setdefault((id(state), desc), {})

    @staticmethod
    def _reaches(state: SDFGState, src: nd.Node, dst: nd.Node, memo: dict[nd.AccessNode, set[nd.Node]]) -> bool:
        """``dst`` is reachable from ``src``, answered from ``memo`` and filled on demand.

        One BFS per source instead of one per (source, target) pair. ``nx.descendants`` omits the
        node itself, which is what ``has_path`` answered here anyway -- every call site compares two
        DISTINCT nodes.
        """
        reach = memo.get(src)
        if reach is None:
            reach = memo[src] = nx.descendants(state._nx, src)
        return dst in reach

    def _last_write(
        self,
        desc: str,
        state: SDFGState,
        access_nodes: dict[str, dict[SDFGState, tuple[OrderedSet[nd.AccessNode], OrderedSet[nd.AccessNode]]]],
    ) -> tuple[SDFGState, nd.AccessNode] | None:
        """The write to ``desc`` in ``state`` that every other write there reaches, i.e. the one whose value leaves."""
        closest_candidate = None
        memo = self._reach_memo(state, desc, None)
        for cand in access_nodes[desc][state][1]:
            if state.out_degree(cand) == 0:
                return (state, cand)
            if closest_candidate is None or self._reaches(state, closest_candidate, cand, memo):
                closest_candidate = cand
        return None if closest_candidate is None else (state, closest_candidate)

    def _branch_final_writes(
        self,
        desc: str,
        cond: ConditionalBlock,
        access_nodes: dict[str, dict[SDFGState, tuple[OrderedSet[nd.AccessNode], OrderedSet[nd.AccessNode]]]],
        idom_dict: dict[ControlFlowRegion, dict[ControlFlowBlock, ControlFlowBlock]],
        access_sets: dict[ControlFlowBlock, tuple[OrderedSet[str], OrderedSet[str]]],
    ) -> list[tuple[SDFGState, nd.AccessNode]] | None:
        """The write whose value leaves each branch of ``cond``, when every path through ``cond`` writes ``desc``.

        ``must_write_state`` refuses a conditional because no single write node stands for it. This answers it with
        one write per branch instead, which ``apply_pass`` merges into one scope, so every arm writes the version the
        reads after ``cond`` use. Every path writes when ``cond`` has an ``else`` branch and, in each branch, the
        states writing ``desc`` dominate its sinks and no nested region writes it. ``None`` otherwise.
        """
        key = (cond, desc)
        if key in self._conditional_writes:
            return self._conditional_writes[key]
        finals: list[tuple[SDFGState, nd.AccessNode]] | None = []
        if not any(condition is None for condition, _ in cond.branches):
            finals = None
        for _, branch in cond.branches if finals is not None else ():
            writers = [b for b in branch.nodes() if desc in access_sets.get(b, ((), ()))[1]]
            if not writers or any(not isinstance(b, SDFGState) for b in writers):
                finals = None
                break
            doms = cfg_analysis.all_dominators(branch, idom_dict[branch])
            sinks = [b for b in branch.nodes() if branch.out_degree(b) == 0]
            # ``all_dominators`` leaves a block out of its own dominators
            if any(w is not sink and w not in doms.get(sink, ()) for w in writers for sink in sinks):
                finals = None
                break
            # The writers all lie on one chain; the last one is dominated by every other.
            last = max(writers, key=lambda w: len(doms[w]))
            write = self._last_write(desc, last, access_nodes)
            if write is None:
                finals = None
                break
            finals.append(write)
        self._conditional_writes[key] = finals
        return finals

    @staticmethod
    def _region_writers(
        region: ControlFlowRegion,
        access_sets: dict[ControlFlowBlock, tuple[set[str], set[str]]],
        writers: dict[ControlFlowRegion, dict[str, list[ControlFlowBlock]]],
    ) -> dict[str, list[ControlFlowBlock]]:
        """The blocks of ``region`` writing each container (nested writes included), memoized in ``writers``."""
        known = writers.get(region)
        if known is None:
            known = writers[region] = defaultdict(list)
            for child in region.nodes():
                for name in access_sets.get(child, ((), ()))[1]:
                    known[name].append(child)
        return known

    def _find_dominating_write(
        self,
        desc: str,
        block: ControlFlowBlock,
        read: nd.AccessNode | InterstateEdge | ConditionalBlock,
        access_nodes: dict[SDFGState, tuple[set[nd.AccessNode], set[nd.AccessNode]]],
        idom_dict: dict[ControlFlowRegion, dict[ControlFlowBlock, ControlFlowBlock]],
        access_sets: dict[ControlFlowBlock, tuple[set[str], set[str]]],
        no_self_shadowing: bool = False,
        must_write_cache: dict[tuple[str, ControlFlowBlock], SDFGState | None] | None = None,
        reach_cache: dict[tuple[int, str], dict[nd.AccessNode, set[nd.Node]]] | None = None,
        intervals: dict[ControlFlowRegion, dict[ControlFlowBlock, tuple[int, int]]] | None = None,
        writers: dict[ControlFlowRegion, dict[str, list[ControlFlowBlock]]] | None = None,
    ) -> tuple[SDFGState, nd.AccessNode] | None:
        if isinstance(read, nd.AccessNode):
            state: SDFGState = block
            # If the read is also a write, it shadows itself.
            iedges = state.in_edges(read)
            if len(iedges) > 0 and any(not e.data.is_empty() for e in iedges) and not no_self_shadowing:
                return (state, read)

            # Find a dominating write within the same state.
            # TODO: Can this be done more efficiently?
            closest_candidate = None
            memo = self._reach_memo(state, desc, reach_cache)
            for cand in access_nodes[desc][state][1]:
                if cand != read and self._reaches(state, cand, read, memo):
                    if closest_candidate is None or self._reaches(state, closest_candidate, cand, memo):
                        closest_candidate = cand
            if closest_candidate is not None:
                return (state, closest_candidate)
        elif isinstance(read, InterstateEdge) and isinstance(block, ConditionalBlock):
            # An edge leaving a conditional that writes on every path reads what its branches wrote.
            finals = self._branch_final_writes(desc, block, access_nodes, idom_dict, access_sets)
            if finals:
                return finals[0]
        elif isinstance(read, InterstateEdge) and isinstance(block, SDFGState):
            # Attempt to find a shadowing write in the current state.
            # TODO: Can this be done more efficiently?
            closest_candidate = None
            memo = self._reach_memo(block, desc, reach_cache)
            for cand in access_nodes[desc][block][1]:
                if closest_candidate is None or self._reaches(block, closest_candidate, cand, memo):
                    closest_candidate = cand
            if closest_candidate is not None:
                return (block, closest_candidate)

        # Find the dominating write state if the current block is not the dominating write state.
        # A candidate is any block strictly dominating the read at its own nesting level. A state
        # qualifies when it writes ``desc``; a control flow REGION qualifies when it writes ``desc``
        # on every path through it (``must_write_state``) -- without that, a canonicalized SDFG
        # whose top level is a sequence of LoopRegions has no candidate at all and every access of
        # a container falls into the undominated (``None``) scope, the producing write included.
        if must_write_cache is None:
            must_write_cache = {}
        if intervals is None:
            intervals = {}
        if writers is None:
            writers = {}
        write_state = None
        pivot_block = block
        region = block.parent_graph
        while region is not None and write_state is None:
            # Compare against ``pivot_block``, not ``block``: above the first level ``pivot_block``
            # is the region CONTAINING the read, and a write inside it need not precede the read.
            # Only a block writing ``desc`` can qualify, so the strict dominators of ``pivot_block`` that do are
            # tried, nearest (largest preorder number) first: the order of a walk up the idom chain.
            numbers = dominator_intervals(region, idom_dict, intervals)
            pivot_pre, pivot_post = numbers[pivot_block]
            candidates = [
                w
                for w in self._region_writers(region, access_sets, writers).get(desc, ())
                if w in numbers and numbers[w][0] < pivot_pre and pivot_post < numbers[w][1]
            ]
            candidates.sort(key=lambda w: numbers[w][0], reverse=True)
            for nblock in candidates:
                if isinstance(nblock, ConditionalBlock):
                    finals = self._branch_final_writes(desc, nblock, access_nodes, idom_dict, access_sets)
                    if finals:
                        return finals[0]
                write_state = must_write_state(desc, nblock, access_sets, idom_dict, must_write_cache)
                if write_state is not None:
                    break
            # No dominating write found in the current control flow graph, check one further up.
            if write_state is None:
                pivot_block = region
                region = region.parent_graph

        # Find a dominating write in the write state, i.e., the 'last' write to the data container.
        if write_state is not None:
            closest_candidate = None
            memo = self._reach_memo(write_state, desc, reach_cache)
            for cand in access_nodes[desc][write_state][1]:
                if write_state.out_degree(cand) == 0:
                    closest_candidate = cand
                    break
                elif closest_candidate is None or self._reaches(write_state, closest_candidate, cand, memo):
                    closest_candidate = cand
            if closest_candidate is not None:
                return (write_state, closest_candidate)

        return None

    def _sees_value_of(
        self,
        desc: str,
        flow: StateFlow,
        write_state: ControlFlowBlock,
        other_write: tuple[ControlFlowBlock, nd.AccessNode] | None,
        access: tuple[ControlFlowBlock, Any],
        reach_cache: dict[tuple[int, str], dict[nd.AccessNode, set[nd.Node]]],
    ) -> bool:
        """Whether ``access``, in the scope of ``other_write``, can observe the value written in ``write_state``.

        Reachability alone is too coarse inside an enclosing loop: its back edge reaches everything, so
        two sibling loops that each write a temporary before reading it looked like one carried chain.
        A value only arrives along a path that does not run ``other_write`` first. Anything this cannot
        decide at state granularity, or an undominated scope with no write to kill it, keeps the old
        answer: merge.
        """
        if other_write is None:
            return True
        # A scope a conditional's final writes formed is killed by EACH of them: avoiding only the first arm's
        # write leaves the other arms as paths around it, and two sibling loops looked like one carried chain.
        kills = self._scope_kills.get((desc, other_write), (other_write,))
        access_state, access_node = access
        # A branch condition reads on entry to its conditional, a block the state flow has an entry for.
        condition_read = isinstance(access_state, ConditionalBlock) and access_node is access_state
        if isinstance(access_state, ConditionalBlock) and isinstance(access_node, InterstateEdge):
            # An edge leaving a conditional reads at its exit: the value either was written inside the conditional
            # or entered it, so ask about the entry, ignoring any kill inside (more merges, never fewer).
            inside = write_state.parent_graph
            while inside is not None and inside is not access_state:
                inside = inside.parent_graph
            if inside is access_state:
                return True
            condition_read = True
        if not all(isinstance(b, SDFGState) for b in (write_state, *(k[0] for k in kills))) or not (
            condition_read or isinstance(access_state, SDFGState)
        ):
            return True
        if any(write_state is kill_state for kill_state, _ in kills):
            return True
        if not flow.reaches_avoiding(write_state, access_state, tuple(kill_state for kill_state, _ in kills)):
            return False
        kill = next((k for k in kills if k[0] is access_state), None)
        if kill is None:
            return True
        kill_state, kill_node = kill
        if not isinstance(access_node, nd.AccessNode) or access_node is kill_node:
            return False
        return not self._reaches(kill_state, kill_node, access_node, self._reach_memo(kill_state, desc, reach_cache))

    def apply_pass(self, top_sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[int, WriteScopeDict]:
        """
        :return: A dictionary mapping each data descriptor name to a dictionary, where writes to that data descriptor
                 and the states they are contained in are mapped to the set of reads and writes (and their states) that
                 are dominated by that write.
        """
        # An analysis changes nothing, so the facts each must-write test derives for a loop's trip count are shared.
        with memoize_facts(top_sdfg):
            return self.write_scopes(top_sdfg, pipeline_results)

    def write_scopes(self, top_sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[int, WriteScopeDict]:
        """:meth:`apply_pass` under one facts memo."""
        top_result: dict[int, WriteScopeDict] = dict()

        access_sets: dict[ControlFlowBlock, tuple[OrderedSet[str], OrderedSet[str]]] = pipeline_results[
            AccessSets.__name__
        ]
        self._conditional_writes: dict[tuple[ConditionalBlock, str], list[tuple[SDFGState, nd.AccessNode]] | None] = {}
        #: Per (container, scope key write), the writes that end that scope's value: its conditional's final writes.
        self._scope_kills: dict[tuple[str, tuple[SDFGState, nd.AccessNode]], tuple] = {}

        # The blocks of ``access_sets``, which spans the whole SDFG tree, per owning SDFG, in its order.
        blocks_of: dict[SDFG, list[tuple[ControlFlowBlock, tuple[OrderedSet[str], OrderedSet[str]]]]] = defaultdict(
            list
        )
        for block, accesses in access_sets.items():
            blocks_of[block.sdfg].append((block, accesses))

        for sdfg in top_sdfg.all_sdfgs_recursive():
            result: WriteScopeDict = defaultdict(lambda: defaultdict(lambda: OrderedSet()))
            idom_dict: dict[ControlFlowRegion, dict[ControlFlowBlock, ControlFlowBlock]] = {}
            for cfg in sdfg.all_control_flow_regions():
                if isinstance(cfg, ConditionalBlock):
                    idom_dict[cfg] = {b: b for _, b in cfg.branches}
                else:
                    idom_dict[cfg] = sdutil.immediate_dominators(cfg.nx, cfg.start_block)
            # Dominator-tree intervals per region, numbered on demand: only merge candidates ask.
            intervals: dict[ControlFlowRegion, dict[ControlFlowBlock, tuple[int, int]]] = {}

            access_nodes: dict[str, dict[SDFGState, tuple[OrderedSet[nd.AccessNode], OrderedSet[nd.AccessNode]]]] = (
                pipeline_results[FindAccessNodes.__name__][sdfg.cfg_id]
            )

            block_reach: dict[ControlFlowBlock, OrderedSet[ControlFlowBlock]] = pipeline_results[
                ControlFlowBlockReachability.__name__
            ]

            # One memo per SDFG: ``must_write_state`` is asked the same (container, block) question
            # once per read on the idom chain, and its region case walks a whole subtree.
            must_write_cache: dict[tuple[str, ControlFlowBlock], SDFGState | None] = {}
            # Same span, same argument: nothing below mutates the graph.
            reach_cache: dict[tuple[int, str], dict[nd.AccessNode, set[nd.Node]]] = {}
            # Per region, the blocks writing each container, in region order.
            writers: dict[ControlFlowRegion, dict[str, list[ControlFlowBlock]]] = {}
            # Built on the first merge candidate: most SDFGs never need it.
            flow: StateFlow | None = None

            # ``(cfg_id, block_id)`` of a state, from per-region index maps: both properties are linear scans.
            state_positions = StatePositions(sdfg)

            anames = sdfg.arrays.keys()
            # Interstate reads indexed by container in ONE walk of ``access_sets``, which spans the
            # whole SDFG tree and was re-walked (and re-parsed) once per candidate. Appended in that
            # same order, so each list is a subsequence of what the per-candidate scan visited.
            iedge_reads: dict[str, list[tuple[ControlFlowBlock, Edge[InterstateEdge]]]] = defaultdict(list)
            # Foreign blocks are skipped: ``idom_dict`` covers only this SDFG, and a clone of it
            # declares the same array names (see the ``desc_states_with_nodes`` note below).
            for block, accesses in blocks_of.get(sdfg, ()):
                if not accesses[0]:
                    continue
                for oedge in block.parent_graph.out_edges(block):
                    for name in oedge.data.free_symbols & anames:
                        if name in accesses[0]:
                            iedge_reads[name].append((block, oedge))
            # A branch condition reads on entry to its conditional, before any branch runs.
            condition_reads: dict[str, list[ConditionalBlock]] = defaultdict(list)
            for block in sdfg.all_control_flow_blocks():
                if isinstance(block, ConditionalBlock):
                    for name in {s for c in block.get_meta_codeblocks() for s in c.get_free_symbols()} & anames:
                        condition_reads[name].append(block)

            for desc in self.shadow_candidates(sdfg):
                # Restrict to states this SDFG owns. With cloned NestedSDFGs after loop
                # fission, cfg_id collisions can make ``FindAccessNodes[sdfg.cfg_id]`` surface
                # states owned by a *different* clone, whose regions are absent from this
                # SDFG's ``idom_dict`` -- ``_find_dominating_write`` then walks up into a
                # missing region and raises ``KeyError``. Mirrors the foreign-block guard on
                # the interstate-edge loop below (``if block.sdfg is not sdfg``).
                # Ordered, not a set: ``SDFGState`` has no ``__hash__``, so a set iterates by id()
                # -- an order that varies run to run (it tracks allocation history, so it shifts
                # with whatever ran earlier in the process). That order becomes the key insertion
                # order of ``result[desc]``, which ScalarFission consumes to allocate new
                # descriptors, so it decides ``find_new_name`` suffixes. Membership is never
                # tested here, so a list costs nothing.
                desc_states_with_nodes = sorted(
                    (s for s in access_nodes[desc].keys() if s.sdfg is sdfg), key=state_positions.key
                )
                for state in desc_states_with_nodes:
                    for read_node in access_nodes[desc][state][0]:
                        write = self._find_dominating_write(
                            desc,
                            state,
                            read_node,
                            access_nodes,
                            idom_dict,
                            access_sets,
                            must_write_cache=must_write_cache,
                            reach_cache=reach_cache,
                            intervals=intervals,
                            writers=writers,
                        )
                        result[desc][write].add((state, read_node))
                # Ensure accesses to interstate edges are also considered.
                for block, oedge in iedge_reads.get(desc, ()):
                    write = self._find_dominating_write(
                        desc,
                        block,
                        oedge.data,
                        access_nodes,
                        idom_dict,
                        access_sets,
                        must_write_cache=must_write_cache,
                        reach_cache=reach_cache,
                        intervals=intervals,
                        writers=writers,
                    )
                    result[desc][write].add((block, oedge.data))
                for block in condition_reads.get(desc, ()):
                    write = self._find_dominating_write(
                        desc,
                        block,
                        block,
                        access_nodes,
                        idom_dict,
                        access_sets,
                        must_write_cache=must_write_cache,
                        reach_cache=reach_cache,
                        intervals=intervals,
                        writers=writers,
                    )
                    result[desc][write].add((block, block))
                # Take care of any write nodes that have not been assigned to a scope yet, i.e., writes that are not
                # dominating any reads and are thus not part of the results yet.
                for state in desc_states_with_nodes:
                    for write_node in access_nodes[desc][state][1]:
                        if not (state, write_node) in result[desc]:
                            write = self._find_dominating_write(
                                desc,
                                state,
                                write_node,
                                access_nodes,
                                idom_dict,
                                access_sets,
                                no_self_shadowing=True,
                                must_write_cache=must_write_cache,
                                reach_cache=reach_cache,
                                intervals=intervals,
                                writers=writers,
                            )
                            result[desc][write].add((state, write_node))

                # A read after a conditional that writes on every path sees the write of whichever branch ran, so the
                # final write of every branch, and what it shadows within its branch, joins the first branch's scope.
                for (_, cdesc), finals in self._conditional_writes.items():
                    if cdesc != desc or not finals or finals[0] not in result[desc]:
                        continue
                    scope = result[desc][finals[0]]
                    self._scope_kills[(desc, finals[0])] = tuple(finals)
                    for other in finals[1:]:
                        for accesses in result[desc].values():
                            accesses.discard(other)
                        scope.update(result[desc].pop(other, OrderedSet()))
                        scope.add(other)

                # If any write A is dominated by another write B and any reads in B's scope are also reachable by A,
                # then merge A and its scope into B's scope. This is what keeps a LOOP-CARRIED chain in one scope:
                # a read early in a loop body is attributed to the write preceding the loop, while the write later in
                # that body feeds it on every subsequent iteration -- the two must not be versioned apart.
                to_remove = OrderedSet()
                for write, accesses in result[desc].items():
                    if write is None:
                        continue
                    write_state, write_node = write
                    dominators = LevelDominators(sdfg, write_state, idom_dict, intervals)
                    reach = block_reach[write_state.parent_graph.cfg_id][write_state]
                    for other_write, other_accesses in result[desc].items():
                        if other_write is not None and other_write[1] is write_node and other_write[0] is write_state:
                            continue
                        # ``dominated_through_region``, not plain membership: a write reported from INSIDE a
                        # dominating region has to be recognised through that region, or the merge is missed
                        # exactly for the region writes newly found by ``must_write_state`` and a loop-carried
                        # chain gets versioned apart.
                        if other_write is None or dominated_through_region(other_write[0], write_state, dominators):
                            noa = len(other_accesses)
                            if noa > 0 and (noa > 1 or list(other_accesses)[0] != other_write):
                                reached = [access for access in other_accesses if access[0] in reach]
                                if reached:
                                    flow = flow or StateFlow(sdfg)
                                if any(
                                    self._sees_value_of(desc, flow, write_state, other_write, access, reach_cache)
                                    for access in reached
                                ):
                                    other_accesses.update(accesses)
                                    other_accesses.add(write)
                                    to_remove.add(write)
                                    result[desc][write] = OrderedSet()
                for write in to_remove:
                    del result[desc][write]
            top_result[sdfg.cfg_id] = result
        return top_result


def covers_full_extent(subset: Range | None, desc: dt.Data) -> bool:
    """Whether ``subset`` provably spans the WHOLE of ``desc``.

    Requires every dimension to run from ``0`` to ``shape - 1`` with unit stride. The proof is by
    symbolic simplification to an exact zero: an expression that does not simplify away is not a
    proof and is rejected, so a symbolic extent is never *assumed* to cover the shape. No
    inequality reasoning is involved, hence nothing beyond the canonicalization-wide
    "symbols are nonnegative" assumption is relied upon.

    :param subset: The memlet subset to test (``None`` never covers).
    :param desc: The data descriptor whose extent must be covered.
    :returns: ``True`` only if coverage of the full extent is proven.
    """
    if not isinstance(subset, Range) or len(subset) != len(desc.shape):
        return False
    for (rb, re, rstep), size in zip(subset.ranges, desc.shape):
        if not symbolic.provably_equal(rstep, 1):
            return False
        if symbolic.simplify(rb) != 0:
            return False
        # The subset is reparsed from strings while the shape carries the declared assumptions, so the
        # same name arrives as two sympy instances that never cancel and coverage is silently refused.
        end, extent = symbolic.equalize_symbols_across(re, size)
        if symbolic.simplify(end - (extent - 1)) != 0:
            return False
    return True


def nested_sdfg_writes_exactly(edge: Edge[Memlet]) -> bool:
    """Whether the ``NestedSDFG`` at the source of ``edge`` writes all of ``edge``'s subset on every run: its body is
    one chain of states, and one of them stores that subset, under the symbol mapping, from a tasklet or as a copy of an
    array, with no WCR and not dynamically (QE init_us_2's ``sk(ig) = ...`` per map iteration, cegterg's
    ``gmap(ig) = nlk(ig, ik)``)."""
    node: nd.NestedSDFG = edge.src
    inner = node.sdfg
    outer = edge.data.subset
    if not isinstance(outer, Range) or edge.data.wcr is not None or edge.data.dynamic:
        return False
    blocks = inner.nodes()
    if not all(isinstance(b, SDFGState) for b in blocks):
        return False
    if any(inner.out_degree(b) > 1 or inner.in_degree(b) > 1 for b in blocks):
        return False
    if any(not e.data.is_unconditional() for e in inner.edges()):
        return False
    assigned = {name for e in inner.edges() for name in e.data.assignments}
    mapping = {name: symbolic.pystr_to_symbolic(str(value)) for name, value in node.symbol_mapping.items()}

    def outer_form(bound: Any) -> Any:
        """``bound`` of the body in the outer SDFG's symbols, matched by name."""
        expr = symbolic.pystr_to_symbolic(bound)
        return expr.subs({sym: mapping[str(sym)] for sym in expr.free_symbols if str(sym) in mapping})

    for state in blocks:
        for access in state.data_nodes():
            if access.data != edge.src_conn:
                continue
            for write in state.in_edges(access):
                memlet = write.data
                subset = memlet.get_dst_subset(write, state)
                copies = isinstance(write.src, nd.AccessNode) and type(inner.arrays[write.src.data]) in (
                    dt.Array,
                    dt.Scalar,
                )
                if (
                    not (copies or isinstance(write.src, nd.Tasklet))
                    or memlet.is_empty()
                    or not stores_whole_subset(write)
                    or not isinstance(subset, Range)
                    or len(subset) != len(outer)
                    or {str(s) for s in subset.free_symbols} & assigned
                ):
                    continue
                if all(
                    symbolic.provably_equal(outer_form(i), o)
                    for inner_bound, outer_bound in zip(subset.ranges, outer.ranges)
                    for i, o in zip(inner_bound, outer_bound)
                ):
                    return True
    return False


def stores_undefined(state: SDFGState, node: nd.Node) -> bool:
    """Whether ``node`` is a tasklet that stores without computing or reading anything (``np.empty`` in a loop body). A
    container of an opaque type is left alone: its elements may have a constructor and a destructor, so that it exists
    at all has an effect."""
    if not isinstance(node, nd.Tasklet) or node.code.as_string.strip() or data_in_edges(state, node):
        return False
    stores = data_out_edges(state, node)
    return (
        bool(stores)
        and not any(isinstance(state.sdfg.arrays[edge.data.data].dtype, dtypes.opaque) for edge in stores)
        and not node.has_side_effects(state.sdfg)
    )


def left_undefined(state: SDFGState, node: nd.AccessNode) -> bool:
    """Whether all that ``node`` is written with is undefined contents, which no read may see."""
    writes = data_in_edges(state, node)
    return bool(writes) and all(stores_undefined(state, edge.src) for edge in writes)


def stores_whole_subset(edge: Edge[Memlet]) -> bool:
    """Whether each run of the store ``edge`` overwrites every element of its subset: it always happens, adds to nothing,
    and is no store through an index array (``x[idx[i]]``), whose subset is all of ``x`` and whose volume is one."""
    if edge.data.dynamic or edge.data.wcr is not None:
        return False
    return not isinstance(edge.src, nd.Tasklet) or edge.data.volume == edge.data.subset.num_elements()


def writes_whole_array(state: SDFGState, edge: Edge[Memlet], desc: dt.Data) -> bool:
    """Whether ``edge`` (an incoming edge of an access node) provably overwrites all of ``desc``.

    Refuses everything that could leave one element of the previous value observable:

    * a WCR edge -- a read-modify-write, not an overwrite;
    * a dynamic edge -- the write may not happen at all;
    * a write handed out of a ``NestedSDFG`` connector -- the outer subset is a propagated
      over-approximation of what the body actually writes, so it proves nothing, unless the body stores
      exactly that subset on every run (:func:`nested_sdfg_writes_exactly`);
    * a write from a ``LibraryNode`` with a non-zero ``beta`` property (BLAS-style accumulate
      nodes: Gemm/Gemv/Symm/Syrk/Einsum...) -- it folds onto the output's PRIOR value in place,
      with no explicit read edge to show it, so the write is a read-modify-write like a WCR one;
    * a write from a reduction ``LibraryNode`` with no ``identity`` -- it has no value to start
      the fold from, so it starts from the output. The expansion emits no init and gives the
      output memlet the node's ``wcr``, which is the same in-place read-modify-write;
    * a subset that does not provably span the whole extent (:func:`covers_full_extent`).

    The whole memlet tree is checked, not just the outer edge: a map that writes ``A[0:N]`` in
    aggregate may still write each element under a WCR or a dynamic (conditional) inner memlet.

    :param state: The state holding ``edge``.
    :param edge: The incoming edge of the written access node.
    :param desc: The written data descriptor.
    :returns: ``True`` only if a full overwrite is proven.
    """
    for tree_edge in state.memlet_tree(edge):
        if not tree_edge.data.is_empty() and not stores_whole_subset(tree_edge):
            return False
        if isinstance(tree_edge.src, nd.NestedSDFG) and not nested_sdfg_writes_exactly(tree_edge):
            return False
        src = tree_edge.src
        if isinstance(src, nd.LibraryNode) and src.folds_onto_output():
            return False
        if isinstance(src, nd.AccessNode) and isinstance(src.desc(state), dt.Stream):
            return False  # it writes as many elements as it holds
        # A write through a view, also one in a map, carries the view's full range, whatever reached the view itself.
        if isinstance(src, nd.AccessNode) and isinstance(src.desc(state), dt.View):
            into_view = data_in_edges(state, src)
            if not into_view or not all(writes_whole_array(state, e, src.desc(state)) for e in into_view):
                return False
    # A map exit's subset is the hull of every write joining it (a ring of boundary writes spans the whole grid):
    # one write, propagated alone through its maps, must cover the extent, and its volume must fill that subset
    # (``aa[i, i]`` over a map is ``aa[0:N, 0:N]`` with volume N). The volume alone is no proof, since elements written
    # twice make up for gaps (``aa[i, i]`` over ``i`` and ``k``, ``a[(2 * i) % N]``).
    if isinstance(edge.src, nd.ExitNode):
        # An edge from outside into the body, as the state of a callback, leaves the exit without an entry
        if state.entry_node(edge.src) is None:
            return False
        alone = [
            propagated_alone(state, leaf)
            for leaf in state.memlet_tree(edge).leaves()
            if not leaf.data.is_empty() and leaves_no_gap(state, leaf)
        ]
        return any(
            symbolic.provably_equal(memlet.volume, memlet.subset.num_elements())
            and covers_full_extent(memlet.subset, desc)
            for memlet in alone
        )
    return covers_full_extent(edge.data.get_dst_subset(edge, state), desc)


def leaves_no_gap(state: SDFGState, leaf: Edge[Memlet]) -> bool:
    """Whether the elements that ``leaf`` writes over the maps it leaves have no gap between them: in each dimension,
    each step of a map parameter is at most as long as what the faster parameters and the written range cover."""
    maps = [hop.src.map for hop in state.memlet_path(leaf)[1:] if isinstance(hop.src, nd.MapExit)]
    ranges = {name: bounds for scope in maps for name, bounds in zip(scope.params, scope.range.ndrange(), strict=True)}
    subset = leaf.data.get_dst_subset(leaf, state)
    if subset is None:
        return False
    # One index per parameter: ``a[i, i]`` moves two
    owner: dict[str, int] = {}
    return all(
        (step == 1 or begin == end) and dimension_has_no_gap(dim, begin, end - begin + 1, ranges, owner)
        for dim, (begin, end, step) in enumerate(subset.ndrange())
    )


def dimension_has_no_gap(
    dim: int,
    begin: symbolic.SymbolicType,
    covered: symbolic.SymbolicType,
    ranges: dict[str, tuple[symbolic.SymbolicType, ...]],
    owner: dict[str, int],
) -> bool:
    """Whether ``covered`` elements from ``begin`` on, moved by the parameters of ``ranges``, touch each other. Enters the
    parameters that move them into ``owner``."""
    index, covered = symbolic.pystr_to_symbolic(begin), symbolic.pystr_to_symbolic(covered)
    waiting = {str(symbol): symbol for symbol in index.free_symbols if str(symbol) in ranges}
    if any(str(symbol) in ranges for symbol in covered.free_symbols) or waiting.keys() & owner.keys():
        return False
    while waiting:
        for name, symbol in waiting.items():
            low, high, step = (symbolic.pystr_to_symbolic(bound) for bound in ranges[name])
            stride, length = sympy.diff(index, symbol) * step, sympy.simplify(high - low + step)
            # A stride that names a parameter is none, as of ``(2 * i) % N``, ``i // 2`` or ``i * i``
            if any(str(s) in ranges for s in stride.free_symbols | length.free_symbols):
                continue
            stride = -stride if stride.is_negative else stride
            if symbolic.provably_equal(stride, covered) or (stride.is_positive and (covered - stride).is_nonnegative):
                break
        else:
            return False
        covered = sympy.simplify(covered + stride * (symbolic.int_floor(length, step) - 1 if step != 1 else length - 1))
        owner[name] = dim
        index = index.subs(symbol, low)  # a tile starts where the parameter of the map around it says
        waiting = {str(s): s for s in index.free_symbols if str(s) in ranges}
        if waiting.keys() & owner.keys():
            return False
    return True


def propagated_alone(state: SDFGState, leaf: Edge[Memlet]) -> Memlet:
    """The memlet of ``leaf`` propagated out of every scope it leaves, without the other writes joining it."""
    memlet = leaf.data
    for hop in state.memlet_path(leaf)[1:]:
        memlet = propagate_memlet(state, memlet, hop.src, union_inner_edges=False)
    return memlet


def fully_overwritten_arrays(sdfg: SDFG) -> set[str]:
    """Transient arrays of ``sdfg`` for which EVERY write provably covers the entire array.

    On such an array -- and only on such an array -- a dominating write is a must-def of the whole
    container, which is the property the dominance-only shadow analysis silently assumes.

    :param sdfg: The SDFG to scan (this SDFG only; nested SDFGs own their own descriptors).
    :returns: The names of the arrays for which full overwrite is proven.
    """
    # A Reference can be pointed at any array and written through it, and that write never shows up
    # on the target's own access nodes -- the scan below would then miss it and "prove" a full
    # overwrite that is not one. Rather than track reference targets, refuse the whole SDFG.
    if any(isinstance(desc, dt.Reference) for desc in sdfg.arrays.values()):
        return set()

    candidates: set[str] = set()
    for name, desc in sdfg.arrays.items():
        # ``type(...) is Array`` on purpose: a View or Reference aliases another container and a
        # ContainerArray holds descriptors rather than values -- none of them is privatizable.
        if type(desc) is not dt.Array or not desc.transient:
            continue
        # Size-1 containers belong to the scalar path; leave them to ``ScalarFission``.
        if desc.total_size == 1:
            continue
        # A persistent/external transient may legitimately carry its value across invocations.
        if not desc.lifetime.is_automatic:
            continue
        # ``may_alias`` means writes through another name can reach this one, so the writes visible
        # on this array's access nodes are not all of its writes.
        if desc.may_alias:
            continue
        candidates.add(name)

    if not candidates:
        return candidates  # nothing to disprove -- skip the scan

    for state in sdfg.states():
        for node in state.data_nodes():
            if node.data not in candidates:
                continue
            desc = sdfg.arrays[node.data]
            for edge in state.in_edges(node):
                if edge.data.is_empty():
                    continue
                if not writes_whole_array(state, edge, desc):
                    candidates.discard(node.data)
                    break
    return candidates


@properties.make_properties
class FissionableScalarWriteShadowScopes(ScalarWriteShadowScopes):
    """Write-shadow scopes of the size-1 transients only, the containers ``ScalarFission`` may touch."""

    CATEGORY: str = "Analysis"

    def shadow_candidates(self, sdfg: SDFG) -> Iterable[str]:
        return [name for name, desc in sdfg.arrays.items() if desc.transient and desc.total_size == 1]


@properties.make_properties
class ArrayWriteShadowScopes(ScalarWriteShadowScopes):
    """
    Write-shadow scopes for transient arrays that every write provably overwrites in full.

    The inherited search decides shadowing by dominance and never looks at a subset. That is exact
    for scalars (any write is a full write) but false in general for arrays: a dominating write of
    ``A[0:k]`` does not shadow a read of ``A[0:N]``, and acting on it would privatize an array that
    still carries elements from a previous iteration -- a silent miscompile.

    This pass re-establishes the missing premise instead of weakening the search: it reports only
    the arrays of :func:`fully_overwritten_arrays`, on which "dominating write" once again means
    "must-def of the whole container". Anything it cannot prove is simply not reported, so the
    consumer sees no candidate and refuses.
    """

    CATEGORY: str = "Analysis"

    def shadow_candidates(self, sdfg: SDFG) -> Iterable[str]:
        return sorted(fully_overwritten_arrays(sdfg))


@properties.make_properties
class AccessRanges(ppl.Pass):
    """
    For each data descriptor, finds all memlets used to access it (read/write ranges).
    """

    CATEGORY: str = "Analysis"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nothing

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified & ppl.Modifies.Memlets

    def apply_pass(self, top_sdfg: SDFG, _) -> dict[int, dict[str, OrderedSet[Memlet]]]:
        """
        :return: A dictionary mapping each data descriptor name to a set of memlets.
        """
        top_result: dict[int, dict[str, OrderedSet[Memlet]]] = dict()

        for sdfg in top_sdfg.all_sdfgs_recursive():
            result: dict[str, OrderedSet[Memlet]] = defaultdict(OrderedSet)
            for state in sdfg.states():
                for anode in state.data_nodes():
                    for e in state.all_edges(anode):
                        if e.dst is anode and e.dst_conn == "set":  # Skip reference sets
                            continue
                        if e.data.is_empty():  # Skip empty memlets
                            continue
                        # Find (hopefully propagated) root memlet
                        e = state.memlet_tree(e).root().edge
                        result[anode.data].add(e.data)
            top_result[sdfg.cfg_id] = result
        return top_result


@dataclass(unsafe_hash=True)
@properties.make_properties
class FindReferenceSources(ppl.Pass):
    """
    For each Reference data descriptor, finds all memlets used to set it. If a Tasklet was used
    to set the reference, the Tasklet is given as a source.
    """

    CATEGORY: str = "Analysis"

    trace_through_code = properties.Property(
        dtype=bool, default=False, category="Parameters", desc="Trace inputs through tasklets."
    )
    recursive = properties.Property(
        dtype=bool, default=False, category="Parameters", desc="Add reference of reference dependencies."
    )

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nothing

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified & ppl.Modifies.Memlets

    def apply_pass(self, top_sdfg: SDFG, _) -> dict[int, dict[str, OrderedSet[Memlet | nd.CodeNode]]]:
        """
        :return: A dictionary mapping each data descriptor name to a set of memlets.
        """
        top_result: dict[int, dict[str, OrderedSet[Memlet | nd.CodeNode]]] = dict()

        for sdfg in top_sdfg.all_sdfgs_recursive():
            result: dict[str, OrderedSet[Memlet]] = defaultdict(OrderedSet)
            reference_descs = OrderedSet(k for k, v in sdfg.arrays.items() if isinstance(v, dt.Reference))
            if not reference_descs:
                top_result[sdfg.cfg_id] = result  # no Reference: every branch below is dead
                continue
            for state in sdfg.states():
                code_sources: dict[str, OrderedSet[nd.CodeNode]] = defaultdict(OrderedSet)
                for anode in state.data_nodes():
                    if anode.data not in reference_descs:
                        continue
                    for e in state.in_edges(anode):
                        if e.dst_conn != "set":
                            continue
                        true_src = state.memlet_path(e)[0].src
                        if isinstance(true_src, nd.CodeNode):
                            # Code  -> Reference
                            result[anode.data].add(true_src)
                            code_sources[anode.data].add(true_src)
                        else:
                            # Array -> Reference
                            result[anode.data].add(align_memlet(state, e, dst=False))

                            # If array is view, add view targets
                            view_targets = sdutil.get_all_view_edges(state, true_src)
                            for te in view_targets:
                                result[anode.data].add(align_memlet(state, te, dst=False))

                        if "views" in anode.out_connectors:  # Reference and view
                            (out_edge,) = state.out_edges_by_connector(anode, "views")
                            if isinstance(out_edge.dst, nd.AccessNode):
                                view_targets = sdutil.get_all_view_nodes(state, out_edge.dst)
                            for target in view_targets:
                                if isinstance(true_src, nd.CodeNode):
                                    # Code  -> Reference
                                    result[target.data].add(true_src)
                                    code_sources[target.data].add(true_src)
                                else:
                                    # Array -> Reference
                                    result[target.data].add(align_memlet(state, e, dst=False))

                # Trace back through code nodes
                if self.trace_through_code:
                    for name, codes in code_sources.items():
                        sources = deque(codes)
                        while sources:
                            src = sources.pop()
                            if isinstance(src, nd.CodeNode):
                                for e in state.in_edges(src):
                                    true_src = state.memlet_path(e)[0].src
                                    if isinstance(true_src, nd.CodeNode):
                                        # Keep traversing backwards
                                        sources.append(true_src)
                                    else:
                                        result[name].add(e.data)

            # Recursively add dependencies of reference dependencies
            if self.recursive:
                for v in result.values():
                    for src in list(v):
                        if not isinstance(v, nd.CodeNode) and src.data in result:
                            v.update(result[src.data])

            top_result[sdfg.cfg_id] = result
        return top_result


@properties.make_properties
class DeriveSDFGConstraints(ppl.Pass):
    CATEGORY: str = "Analysis"

    assume_max_data_size = properties.Property(
        dtype=int,
        default=None,
        allow_none=True,
        category="Applicability",
        desc="Assume that all data containers have no dimension larger than "
        "this value. If None, no assumption is made.",
    )

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nothing

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        # If anything was modified, reapply
        return modified & ppl.Modifies.Everything

    def _derive_parameter_datasize_constraints(self, sdfg: SDFG, invariants: dict[str, OrderedSet[str]]) -> None:
        handled = OrderedSet()
        for arr in sdfg.arrays.values():
            for dim in arr.shape:
                if isinstance(dim, symbolic.symbol) and not dim in handled:
                    ds = str(dim)
                    if ds not in invariants:
                        invariants[ds] = OrderedSet()
                    invariants[ds].add(f"{ds} > 0")
                    if self.assume_max_data_size is not None:
                        invariants[ds].add(f"{ds} <= {self.assume_max_data_size}")
                    handled.add(ds)

    def apply_pass(
        self, sdfg: SDFG, _
    ) -> tuple[dict[str, OrderedSet[str]], dict[str, OrderedSet[str]], dict[str, OrderedSet[str]]]:
        invariants: dict[str, OrderedSet[str]] = {}
        self._derive_parameter_datasize_constraints(sdfg, invariants)
        return {}, invariants, {}


class StatePropagation(ppl.ControlFlowRegionPass):
    """
    Analyze a control flow region to determine the number of times each block inside of it is executed in the form of a
    symbolic expression, or a concrete number where possible.
    Each control flow block is marked with a symbolic expression for the number of executions, and a boolean flag to
    indicate whether the number of executions is dynamic or not. A combination of dynamic being set to true and the
    number of executions being 0 indicates that the number of executions is dynamically unbounded.
    Additionally, the pass annotates each block with a `ranges` property, which indicates for loop variables defined
    at that block what range of values the variable may take on.
    The SDFG the pass is applied to is executed exactly once, so the counts of a nested SDFG analyzed on its own are
    per invocation (as memlet propagation out of it requires). An SDFG nested in the analyzed one is executed as many
    times as its parent state is.
    Note: This path directly annotates the graph.
    This pass is what ``dace.sdfg.propagation.propagate_states`` runs, and is based on its former state-machine
    algorithm, with significant simplifications thanks to the use of control flow regions.
    """

    CATEGORY: str = "Analysis"

    def __init__(self):
        super().__init__()
        self.top_down = True
        self.apply_to_conditionals = True
        self._analyzed_sdfg: SDFG | None = None

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[int, Any | None] | None:
        self._analyzed_sdfg = sdfg
        try:
            return super().apply_pass(sdfg, pipeline_results)
        finally:
            self._analyzed_sdfg = None

    def depends_on(self):
        return [ControlFlowBlockReachability]

    def _propagate_in_cfg(
        self,
        cfg: ControlFlowRegion,
        reachable: dict[ControlFlowBlock, OrderedSet[ControlFlowBlock]],
        starting_executions: int,
        starting_dynamic_executions: bool,
    ):
        visited_blocks: OrderedSet[ControlFlowBlock] = OrderedSet()
        traversal_q: deque[tuple[ControlFlowBlock, int, bool, list[str]]] = deque()
        traversal_q.append((cfg.start_block, starting_executions, starting_dynamic_executions, []))
        while traversal_q:
            (block, proposed_executions, proposed_dynamic, itvar_stack) = traversal_q.pop()
            out_edges = cfg.out_edges(block)
            if block in visited_blocks:
                # This block has already been visited, meaning there are multiple paths towards this block.
                if proposed_executions == 0 and proposed_dynamic:
                    block.executions = 0
                    block.dynamic_executions = True
                else:
                    block.executions = sympy.Max(block.executions, proposed_executions)
                    block.dynamic_executions = block.dynamic_executions or proposed_dynamic
            elif proposed_dynamic and proposed_executions == 0:
                # We're propagating a dynamic unbounded number of executions, which always gets propagated
                # unconditionally. Propagate to all children.
                visited_blocks.add(block)
                block.executions = proposed_executions
                block.dynamic_executions = proposed_dynamic
                # This gets pushed through to all children unconditionally.
                if len(out_edges) > 0:
                    for oedge in out_edges:
                        traversal_q.append((oedge.dst, proposed_executions, proposed_dynamic, itvar_stack))
            else:
                # If the state hasn't been visited yet and we're not propagating a dynamic unbounded number of
                # executions, we calculate the number of executions for the next state(s) and continue propagating.
                visited_blocks.add(block)
                block.executions = proposed_executions
                block.dynamic_executions = proposed_dynamic
                if len(out_edges) == 1:
                    # Continue with the only child state.
                    if not out_edges[0].data.is_unconditional():
                        # If the transition to the child state is based on a condition, this state could be an implicit
                        # exit state. The child state's number of executions is thus only given as an upper bound and
                        # marked as dynamic.
                        proposed_dynamic = True
                    traversal_q.append((out_edges[0].dst, proposed_executions, proposed_dynamic, itvar_stack))
                elif len(out_edges) > 1:
                    # Conditional split
                    for oedge in out_edges:
                        traversal_q.append((oedge.dst, block.executions, True, itvar_stack))

        # Check if the CFG contains any cycles. Any cycles left in the graph (after control flow raising) are
        # irreducible control flow and thus lead to a dynamically unbounded number of executions. Mark any block
        # inside and reachable from any block inside the cycle as dynamically unbounded, irrespectively of what it was
        # marked as before.
        cycles: Iterable[Iterable[ControlFlowBlock]] = cfg.find_cycles()
        for cycle in cycles:
            for blk in cycle:
                blk.executions = 0
                blk.dynamic_executions = True
                for reached in reachable[blk]:
                    reached.executions = 0
                    blk.dynamic_executions = True

    def apply(self, region: AbstractControlFlowRegion, pipeline_results: dict[str, Any]) -> None:
        if isinstance(region, ConditionalBlock):
            # In a conditional block, each branch is executed up to as many times as the conditional block itself is.
            # TODO(later): We may be able to derive ranges here based on the branch conditions too.
            for _, b in region.branches:
                b.executions = region.executions
                b.dynamic_executions = True
                b.ranges = region.ranges
        else:
            if isinstance(region, SDFG):
                # The analyzed (or root) SDFG is executed exactly once, any other, nested SDFG is executed as many times
                # as the parent state is.
                if region is self._analyzed_sdfg or region is region.root_sdfg:
                    region.executions = 1
                    region.dynamic_executions = False
                elif region.parent:
                    region.executions = region.parent.executions
                    region.dynamic_executions = region.parent.dynamic_executions

            # Clear existing annotations.
            for blk in region.nodes():
                blk.executions = 0
                blk.dynamic_executions = True
                blk.ranges = region.ranges

            # Determine the number of executions for the start block within this region. In the case of loops, this
            # is dependent on the number of loop iterations - where they can be determined. Where they may not be
            # determined, the number of iterations is assumed to be dynamically unbounded. For any other control flow
            # region, the start block is executed as many times as the region itself is.
            starting_execs = region.executions
            starting_dynamic = region.dynamic_executions
            if isinstance(region, LoopRegion):
                # If inside a loop, add range information if possible.
                start = loop_analysis.get_init_assignment(region)
                stop = loop_analysis.get_loop_end(region)
                stride = loop_analysis.get_loop_stride(region)
                if start is not None and stop is not None and stride is not None and region.loop_variable:
                    # This inequality needs to be checked exactly like this due to constraints in sympy/symbolic
                    # expressions, do not simplify!
                    if (stride < 0) == True:
                        rng = (stop, start, -stride)
                    else:
                        rng = (start, stop, stride)
                    for blk in region.nodes():
                        blk.ranges[str(region.loop_variable)] = Range([rng])

                    # Get surrounding iteration variables for the case of nested loops.
                    itvar_stack = []
                    par = region.parent_graph
                    while par is not None and not isinstance(par, SDFG):
                        if isinstance(par, LoopRegion) and par.loop_variable:
                            itvar_stack.append(par.loop_variable)
                        par = par.parent_graph

                    # Calculate the number of loop executions.
                    # This resolves ranges based on the order of iteration variables from surrounding loops.
                    loop_executions = symbolic.ceil_div((stop + 1) - start, stride)
                    for outer_itvar_string in itvar_stack:
                        outer_range = region.ranges[outer_itvar_string]
                        outer_start = outer_range[0][0]
                        outer_stop = outer_range[0][1]
                        outer_stride = outer_range[0][2]
                        outer_itvar = symbolic.pystr_to_symbolic(outer_itvar_string)
                        exec_repl = loop_executions.subs({outer_itvar: (outer_itvar * outer_stride + outer_start)})
                        sum_rng = (outer_itvar, 0, symbolic.ceil_div(outer_stop - outer_start, outer_stride))
                        loop_executions = sympy.Sum(exec_repl, sum_rng)
                        # A sum over a rounding has no closed form, and SymPy does not stop looking for one
                        if exec_repl.is_polynomial(outer_itvar) and not exec_repl.has(sympy.Sum):
                            loop_executions = loop_executions.doit()
                    starting_execs = loop_executions if loop_executions.free_symbols else loop_executions.doit()
                    starting_dynamic = region.dynamic_executions
                else:
                    starting_execs = 0
                    starting_dynamic = True

            # Propagate the number of executions.
            self._propagate_in_cfg(
                region,
                pipeline_results[ControlFlowBlockReachability.__name__][region.cfg_id],
                starting_execs,
                starting_dynamic,
            )


@properties.make_properties
class ConditionUniqueWrites(ppl.Pass):
    """
    Finds all access nodes in ConditionalBlocks, which are not written in all branches (i.e. these locations are not guaranteed to be written to).
    """

    CATEGORY: str = "Analysis"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nothing

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        # If anything was modified, reapply
        return modified & ppl.Modifies.CFG

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, top_sdfg: SDFG, pipeline_res: dict[str, Any]) -> OrderedSet[nd.AccessNode]:
        """
        :return: A set of access nodes, which are unique writes in conditional blocks.
        """
        cond_unique = OrderedSet()
        for cfb in top_sdfg.all_control_flow_blocks(recursive=True):
            if not isinstance(cfb, ConditionalBlock):
                continue

            # No else branch -> all access nodes are unique
            if not any(cnd is None for cnd, br in cfb.branches):
                cond_unique.update(an for an in cfb.data_nodes())
                continue

            # Build a mapping of access_node -> written subset -> set of branches it appears in
            access_write_branch = {}
            for _, br in cfb.branches:
                for st in br.states():
                    for an in st.data_nodes():
                        array_name = an.data
                        write_subsets = OrderedSet(e.data.dst_subset for e in st.in_edges(an))
                        wss = str(write_subsets)
                        if array_name not in access_write_branch:
                            access_write_branch[array_name] = {}
                        if wss not in access_write_branch[array_name]:
                            access_write_branch[array_name][wss] = {
                                "branches": OrderedSet(),
                                "access_nodes": OrderedSet(),
                            }
                        access_write_branch[array_name][wss]["branches"].add(br)
                        access_write_branch[array_name][wss]["access_nodes"].add(an)

            # Eliminate all write subset that appear in all branches
            for array_name, ws_br in list(access_write_branch.items()):
                to_remove = []
                for wss, brd in list(ws_br.items()):
                    if len(brd["branches"]) == len(cfb.branches):
                        to_remove.append(wss)
                for wss in to_remove:
                    del ws_br[wss]
                if len(ws_br) == 0:
                    del access_write_branch[array_name]

            # All remaining access nodes are unique
            for array_name, ws_br in access_write_branch.items():
                for wss, brd in ws_br.items():
                    cond_unique.update(brd["access_nodes"])

        return cond_unique
