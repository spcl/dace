# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Transformation helper API."""

import ast
import copy
import itertools
import warnings
from collections.abc import Collection, Iterable
from collections.abc import Set as AbstractSet

from ordered_set import OrderedSet

import dace
import dace.subsets as subsets
from dace import data, dtypes, symbolic, typeclass
from dace.graphlib import MultiDiGraph
from dace.memlet import Memlet
from dace.properties import CodeBlock
from dace.sdfg import SDFG, InterstateEdge, SDFGState, graph, nodes, utils
from dace.sdfg.graph import Edge, MultiConnectorEdge, SubgraphView
from dace.sdfg.premise_repo import move_premises
from dace.sdfg.scope import ScopeSubgraphView, ScopeTree
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    ConditionalBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    ReturnBlock,
    StateSubgraphView,
    SymbolResolver,
)
from dace.subsets import Range, union
from dace.symbolic import as_expr
from dace.symbolic_facts import SMALL_CONSTANT_EXTENT


def names_in(code: str | ast.AST) -> OrderedSet[str]:
    """Every ``ast.Name`` identifier in Python source ``code`` or AST node, in walk order."""
    tree = ast.parse(code) if isinstance(code, str) else code
    return OrderedSet(n.id for n in ast.walk(tree) if isinstance(n, ast.Name))


def staying_descriptor_symbols(sdfg: SDFG, states: list[SDFGState], moved: Collection[str]) -> OrderedSet[str]:
    """Symbols mentioned by descriptors outside ``states`` (excluding moved and inside descriptors)."""
    inner = {
        id(nested)
        for state in states
        for node in state.nodes()
        if isinstance(node, nodes.NestedSDFG)
        for nested in node.sdfg.all_sdfgs_recursive()
    }
    found: OrderedSet[str] = OrderedSet()
    for nested in sdfg.all_sdfgs_recursive():
        if id(nested) in inner:
            continue
        for name, desc in nested.arrays.items():
            if nested is not sdfg or name not in moved:
                found.update(str(s) for s in desc.free_symbols)
    return found


def map_to_loops(sdfg: SDFG, entry: nodes.MapEntry) -> None:
    """Turn the map at ``entry``, at the top of a state of ``sdfg``, into one loop per dimension."""
    # Imported here: both transformations import this module
    from dace.transformation.dataflow.map_expansion import MapExpansion
    from dace.transformation.dataflow.map_for_loop import MapToForLoop

    # MapToForLoop takes one dimension. The innermost goes first: the wrapper it leaves under a map goes with that map
    entries = MapExpansion.apply_to(sdfg, map_entry=entry) if len(entry.map.params) > 1 else [entry]
    for level in reversed(entries):
        MapToForLoop.apply_to(sdfg, map_entry=level)


def nest_sdfg_subgraph(
    sdfg: SDFG, subgraph: SubgraphView, start: ControlFlowBlock | None = None, keep_outside: Collection[str] = ()
) -> SDFGState:
    """Nest an SDFG state/interstate subgraph; returns the state holding the NestedSDFG."""

    # Nest states
    blocks: list[ControlFlowBlock] = subgraph.nodes()
    return_state = None
    if len(blocks) > 1 or isinstance(blocks[0], AbstractControlFlowRegion):
        # Avoid cyclic imports
        from dace.transformation.passes.analysis import loop_analysis

        graph: ControlFlowRegion = blocks[0].parent_graph
        if start is not None:
            source_node = start
        else:
            src_nodes = subgraph.source_nodes()
            if len(src_nodes) != 1:
                raise ValueError(
                    "Ambiguous start state of the SDFG subgraph. "
                    'Please provide the start state via the "start" argument.'
                )
            source_node = src_nodes[0]

        sink_nodes = subgraph.sink_nodes()
        if len(sink_nodes) != 1:
            raise NotImplementedError
        sink_node = sink_nodes[0]

        all_blocks: list[ControlFlowBlock] = []
        is_edges: list[Edge[InterstateEdge]] = []
        for b in blocks:
            if isinstance(b, AbstractControlFlowRegion):
                all_blocks.append(b)
                all_blocks.extend(b.all_control_flow_blocks())
                is_edges.extend(b.all_interstate_edges())
            else:
                all_blocks.append(b)
        states: list[SDFGState] = [b for b in all_blocks if isinstance(b, SDFGState)]
        for src in blocks:
            for dst in blocks:
                is_edges.extend(graph.edges_between(src, dst))
        return_blocks: set[ReturnBlock] = {b for b in all_blocks if isinstance(b, ReturnBlock)}
        if len(return_blocks) > 0:
            did_return_inner = "_did_ret_from_nsdfg"
            did_return_inner = sdfg._find_new_name(did_return_inner)
            sdfg.add_scalar(did_return_inner, dtypes.int32, transient=True)
        else:
            did_return_inner = None

        # Find read/write sets
        read_set, write_set = set(), set()
        for state in states:
            rset, wset = state.read_and_write_sets()
            read_set |= rset
            write_set |= wset
            # An empty-memlet-only node moves no data; keep its container descriptor in the nest.
            read_set |= {n.data for n in state.data_nodes()} - rset - wset
            # Add to write set also scalars between tasklets
            for src_node in state.nodes():
                if not isinstance(src_node, nodes.Tasklet):
                    continue
                for dst_node in state.nodes():
                    if src_node is dst_node:
                        continue
                    if not isinstance(dst_node, nodes.Tasklet):
                        continue
                    for e in state.edges_between(src_node, dst_node):
                        if e.data.data and e.data.data in sdfg.arrays:
                            write_set.add(e.data.data)
        # Add data from edges
        for edge in is_edges:
            for s in edge.data.free_symbols:
                if s in sdfg.arrays:
                    read_set.add(s)
        for blk in all_blocks:
            if isinstance(blk, ConditionalBlock):
                for c, _ in blk.branches:
                    if c is not None:
                        for s in c.get_free_symbols():
                            if s in sdfg.arrays:
                                read_set.add(s)
            elif isinstance(blk, LoopRegion):
                for s in blk.loop_condition.get_free_symbols():
                    if s in sdfg.arrays:
                        read_set.add(s)

        # Transients used only inside the subgraph move into the nest; include region blocks.
        rw_set = read_set | write_set
        inside = set(all_blocks)
        outside_names: set[str] = set()
        for block in sdfg.all_control_flow_blocks():
            if block in inside:
                continue
            if isinstance(block, SDFGState):
                outside_names.update(n.data for n in block.data_nodes())
            elif isinstance(block, ConditionalBlock):
                for c, _ in block.branches:
                    if c is not None:
                        outside_names.update(c.get_free_symbols())
            elif isinstance(block, LoopRegion):
                outside_names.update(block.loop_condition.get_free_symbols())
        # A promoted scalar read by name on an interstate edge is still used; keep it outside.
        for edge in sdfg.all_interstate_edges():
            if edge.src not in inside or edge.dst not in inside:
                outside_names.update(edge.data.free_symbols)
        unique_set = set()
        for name in rw_set:
            if sdfg.arrays[name].transient and name not in outside_names and name not in keep_outside:
                unique_set.add(name)

        # Connectors stay ordered for deterministic IN_n/OUT_n; constants read only inside stay constants of the nest.
        constant_reads = {n for n in read_set if n in sdfg.constants_prop and n not in write_set}
        read_set = OrderedSet(
            sorted(
                n for n in read_set if n not in constant_reads and (n not in unique_set or not sdfg.arrays[n].transient)
            )
        )
        write_set = OrderedSet(sorted(n for n in write_set if n not in unique_set or not sdfg.arrays[n].transient))

        # Index defined symbols once; moved descriptors are evaluated in the nest.
        use_sites, all_descriptor_symbols = loop_analysis.symbol_use_sites(sdfg)
        descriptor_symbols = staying_descriptor_symbols(sdfg, states, unique_set)
        inside_sites: set[int] = {id(b) for b in all_blocks}
        inside_sites.update(id(e) for e in is_edges)
        # Read before anything assigns them, so the value comes from this SDFG's caller.
        incoming_symbols = sdfg.free_symbols

        defined_symbols = set()
        strictly_defined_symbols = set()
        internal_symbols: set[str] = set()
        unobserved_symbols: OrderedSet[str] = OrderedSet()
        for e in is_edges:
            defined_symbols.update(set(e.data.assignments.keys()))
            for k, v in e.data.assignments.items():
                try:
                    self_referencing = k in {str(a) for a in symbolic.pystr_to_symbolic(v).args}
                except AttributeError:
                    # `symbolic.pystr_to_symbolic` may return bool, which doesn't have attribute `args`
                    continue
                if self_referencing:
                    continue
                # Do not map symbols the subgraph owns; that makes them free at the parent boundary.
                observed = loop_analysis.symbol_used_outside(k, inside_sites, use_sites, descriptor_symbols)
                if not observed:
                    # Parent values are not returned unless the subgraph assigns them.
                    unobserved_symbols.add(k)
                if k not in incoming_symbols and not observed:
                    internal_symbols.add(k)
                    strictly_defined_symbols.add(k)
                elif k not in sdfg.symbols:
                    strictly_defined_symbols.add(k)
        # A counter is internal only if its init binds it outright and nothing outside the loop observes it.
        loop_regions: list[LoopRegion] = [b for b in all_blocks if isinstance(b, LoopRegion) and b.loop_variable]
        internal_counters: set[str] = set()
        external_counters: set[str] = set()
        # Counters initialized by the subgraph are neither mapped nor declared for the parent.
        outright_counters: set[str] = set()
        for b in loop_regions:
            defined_symbols.add(b.loop_variable)
            # Missing init assignment means external value: keep declaration and outbound propagation.
            init = loop_analysis.get_init_assignment(b) if b.init_statement else None
            binds_outright = not b.init_statement or (
                init is not None and b.loop_variable not in symbolic.free_symbols_and_functions(init)
            )
            if binds_outright:
                outright_counters.add(b.loop_variable)
            internal = binds_outright and not loop_analysis.counter_used_outside_loop(
                b.loop_variable, b, sdfg, use_sites=use_sites, descriptor_symbols=descriptor_symbols
            )
            (internal_counters if internal else external_counters).add(b.loop_variable)
        # A name shared by regions is internal only if every binding region binds it internally.
        internal_counters -= external_counters
        strictly_defined_symbols.update(internal_counters)
        # Symbols assigned on every edge out of the start deaden the caller value: do not map them in.
        start_edges = graph.out_edges(source_node)
        outright_assigned: set[str] = set()
        if start_edges and all(e.dst in blocks for e in start_edges):
            outright_assigned = set.intersection(*(set(e.data.assignments) for e in start_edges))
            outright_assigned -= source_node.free_symbols
            for e in start_edges:
                outright_assigned -= e.data.free_symbols

        was_start = (
            graph.in_degree(source_node) == 0 or graph._start_block is not None
        ) and graph.start_block is source_node
        return_state = new_state = graph.add_state(
            "nested_sdfg_parent", is_start_block=was_start and len(return_blocks) == 0
        )

        # Nested conditional return: after the new nested SDFG, return if the inner return fired.
        ret_cond = None
        if len(return_blocks) > 0:
            ret_cond = ConditionalBlock("return_" + sdfg.label + "_from_nested", sdfg, graph)
            graph.add_node(ret_cond, ensure_unique_name=True)
            ret_branch = ControlFlowRegion("return_" + sdfg.label + "_from_nested_body", sdfg, ret_cond)
            ret_block = ReturnBlock("return", sdfg, ret_branch)
            ret_branch.add_node(ret_block)
            ret_cond.add_branch(CodeBlock(did_return_inner), ret_branch)

        nsdfg = SDFG("nested_sdfg", constants=sdfg.constants_prop, parent=new_state)
        nsdfg.add_node(source_node, is_start_block=True)
        nsdfg.add_nodes_from([s for s in blocks if s is not source_node])
        for e in subgraph.edges():
            nsdfg.add_edge(e.src, e.dst, e.data)
        # SDFGs nested in the moved states now have the new SDFG as their parent
        for state in nsdfg.states():
            for node in state.nodes():
                if isinstance(node, nodes.NestedSDFG):
                    node.sdfg.parent_sdfg = nsdfg

        # Annotate any transitions to return blocks in the inner, nested SDFG by first setting the added transient
        # scalar to 1 / true to detect that the inner SDFG returned.
        if len(return_blocks) > 0:
            for blk in nsdfg.all_control_flow_blocks():
                if blk in return_blocks:
                    pre_state = blk.parent_graph.add_state_before(blk)
                    did_ret_tasklet = pre_state.add_tasklet("__did_ret_set", {}, {"out"}, "out = 1")
                    did_ret_access = pre_state.add_access(did_return_inner)
                    pre_state.add_edge(did_ret_tasklet, "out", did_ret_access, None, Memlet(did_return_inner + "[0]"))
                    write_set.add(did_return_inner)

        if ret_cond is not None:
            pre_state = graph.add_state("before_nested_sdfg_parent", is_start_block=was_start)
            for e in graph.in_edges(source_node):
                graph.add_edge(e.src, pre_state, e.data)
            did_ret_tasklet = pre_state.add_tasklet("__did_ret_init", {}, {"out"}, "out = 0")
            did_ret_access = pre_state.add_access(did_return_inner)
            pre_state.add_edge(did_ret_tasklet, "out", did_ret_access, None, Memlet(did_return_inner + "[0]"))
            graph.add_edge(pre_state, new_state, InterstateEdge())
            graph.add_edge(new_state, ret_cond, InterstateEdge())
            for e in graph.out_edges(sink_node):
                graph.add_edge(ret_cond, e.dst, e.data)
        else:
            for e in graph.in_edges(source_node):
                graph.add_edge(e.src, new_state, e.data)
            for e in graph.out_edges(sink_node):
                graph.add_edge(new_state, e.dst, e.data)

        graph.remove_nodes_from(blocks)

        # Add NestedSDFG arrays
        for name in sorted(read_set | write_set):
            nsdfg.arrays[name] = copy.deepcopy(sdfg.arrays[name])
            nsdfg.arrays[name].transient = False
        for name in sorted(unique_set - constant_reads):
            nsdfg.arrays[name] = sdfg.arrays[name]
            sdfg.remove_data(name, validate=False)
        for name in sorted(constant_reads):
            nsdfg.arrays[name] = copy.deepcopy(sdfg.arrays[name])

        # Exported symbols cross boundary via symbol-scalar-symbol conversion: inside nest, then after the state.
        ndefined_symbols = OrderedSet()
        out_mapping = {}
        out_state = None
        # Loop init binds the variable; edge-assigned undeclared names take their edge type.
        types = {**sdfg.symbols, **nsdfg.symbols}
        enclosing = graph
        while enclosing is not None and enclosing is not sdfg:
            types.update(enclosing.new_symbols(types))
            enclosing = enclosing.parent_graph
        for region in nsdfg.all_control_flow_regions():
            types.update(region.new_symbols(types))
        for e in nsdfg.all_interstate_edges():
            ndefined_symbols.update(e.data.assignments)
            types.update({k: v for k, v in e.data.new_symbols(nsdfg, types).items() if k not in types})
        # Drop dead exported-symbol scalar and state when nothing outside reads them.
        ndefined_symbols -= internal_symbols
        ndefined_symbols.difference_update(unobserved_symbols)
        # Export a counter only if observed outside; unconditional export adds a component and breaks MapFission.
        for b in loop_regions:
            if b.init_statement:
                if b.loop_variable in internal_counters:
                    ndefined_symbols.discard(b.loop_variable)
                else:
                    ndefined_symbols.add(b.loop_variable)
        if ndefined_symbols:
            # Type exported symbols before mutating the graph; a counter's loop is authoritative for its type.
            counter_regions = {b.loop_variable: b for b in loop_regions}
            symbol_dtypes: dict[str, dtypes.typeclass] = {}
            for s in ndefined_symbols:
                if s in types:
                    symbol_dtypes[s] = types[s]
                else:
                    region = counter_regions.get(s)
                    inferred = region.new_symbols(sdfg.symbols) if region is not None else {}
                    if s not in inferred:
                        raise KeyError(
                            f"symbol {s} is assigned inside the nested subgraph but declared "
                            f"nowhere it can be typed from (neither SDFG's symbols, nor a loop "
                            f"iterator); cannot build its symbol-scalar-symbol output"
                        )
                    symbol_dtypes[s] = inferred[s]

            out_state = nsdfg.add_state("symbolic_output")
            nsdfg.add_edge(sink_node, out_state, InterstateEdge())
            for s in ndefined_symbols:
                dtype = symbol_dtypes[s]
                # The connector connects the two scalars by name, so it must be free in both SDFGs
                name = sdfg._find_new_name(f"__sym_out_{s}")
                suffix = 0
                while nsdfg.is_name_used(name):
                    name = sdfg._find_new_name(f"__sym_out_{s}_{suffix}")
                    suffix += 1
                sdfg.add_scalar(name, dtype, transient=True)
                out_mapping[s] = name
                nname, ndesc = nsdfg.add_scalar(name, dtype)
                # Part (1)
                tasklet = out_state.add_tasklet(f"set_{nname}", {}, {"__out"}, f"__out = {s}")
                acc = out_state.add_access(nname)
                out_state.add_edge(tasklet, "__out", acc, None, Memlet.from_array(nname, ndesc))
                write_set.add(name)

        # Map only symbols the nest reads or assigns; strictly defined counters stay internal.
        # Interstate assignment targets still cross the boundary.
        fsymbols = set(nsdfg.free_symbols)
        fsymbols.update(defined_symbols)
        fsymbols = fsymbols - strictly_defined_symbols - outright_counters - outright_assigned
        mapping = {s: s for s in sorted(fsymbols)}
        cnode = new_state.add_nested_sdfg(
            nsdfg, read_set, write_set, mapping, bound_inside=outright_counters | outright_assigned
        )
        move_premises(sdfg, nsdfg)
        for s in sorted(strictly_defined_symbols):
            if s in sdfg.symbols:
                # Assigned symbols keep their declared type inside the nest.
                if s not in nsdfg.symbols:
                    nsdfg.add_symbol(s, sdfg.symbols[s])
                sdfg.remove_symbol(s)

        # Connect input/output data of the subgraph to the NestedSDFG node.
        for name in read_set:
            r = new_state.add_read(name)
            new_state.add_edge(r, None, cnode, name, Memlet.from_array(name, sdfg.arrays[name]))
        for name in write_set:
            w = new_state.add_write(name)
            # A boundary write may cover only part of the container; keep the subset so copy-in cannot be skipped.
            written = Memlet.from_array(name, sdfg.arrays[name])
            written.dynamic = True
            new_state.add_edge(cnode, name, w, None, written)

        # Part (2)
        if out_state is not None:
            extra_state = graph.add_state("symbolic_output")
            for e in graph.out_edges(new_state):
                graph.add_edge(extra_state, e.dst, e.data)
                graph.remove_edge(e)
            graph.add_edge(new_state, extra_state, InterstateEdge(assignments=out_mapping))
            new_state = extra_state

    else:
        return_state = blocks[0]

    return return_state


def nest_sdfg_control_flow(sdfg: SDFG):
    """Partition ``sdfg`` into subgraphs and nest them."""
    for nd in sdfg.nodes():
        if isinstance(nd, AbstractControlFlowRegion):
            nest_sdfg_subgraph(sdfg, SubgraphView(sdfg, [nd]))


def drop_folded_boundary_edge(
    sdfg: SDFG,
    state: SDFGState,
    edge: MultiConnectorEdge,
    kept: MultiConnectorEdge,
    nested_sdfg: nodes.NestedSDFG,
    is_input: bool,
) -> None:
    """Fold ``edge`` into ``kept``, widen the shared connector, and reattach ordering edges to its new owner."""
    kept_level, level = state.memlet_tree(kept).parent, state.memlet_tree(edge).parent
    while kept_level is not None and level is not None and kept_level.edge is not level.edge:
        kept_memlet, memlet = kept_level.edge.data, level.edge.data
        if kept_memlet.data == memlet.data and kept_memlet.subset is not None and memlet.subset is not None:
            widened = union(kept_memlet.subset, memlet.subset, SymbolResolver().facts_at(state))
            kept_memlet.subset = widened if widened is not None else Range.from_array(sdfg.arrays[kept_memlet.data])
        kept_level, level = kept_level.parent, level.parent
    outer = edge.src if is_input else edge.dst
    # Record the far end of the memlet path before removal; ordering edges on the access node beyond the map go stale.
    path = state.memlet_path(edge)
    path_end = path[0].src if is_input else path[-1].dst
    # Anchor re-stated ordering to what delivered the folded write (last hop source or nested SDFG), not kept's node.
    anchor = nested_sdfg if path[-1] is edge else path[-1].src
    # Inner endpoint already moved with its connectors; prune only the parent-side path.
    inner = edge.dst if is_input else edge.src
    kept_in, kept_out = dict(inner.in_connectors), dict(inner.out_connectors)
    utils.remove_edge_and_dangling_path(state, edge)
    for name, dtype in kept_in.items():
        if name not in inner.in_connectors:
            inner.add_in_connector(name, dtype, force=True)
    for name, dtype in kept_out.items():
        if name not in inner.out_connectors:
            inner.add_out_connector(name, dtype, force=True)
    if is_input:
        # Drop paths whose endpoint has no other use; construct a fresh Memlet per edge.
        if (
            outer in state.nodes()
            and state.degree(outer) > 0
            and not any(e.dst is nested_sdfg for e in state.out_edges(outer))
        ):
            state.add_nedge(outer, nested_sdfg, Memlet())
        return
    if utils.reanchor_stranded_ordering(state, path_end, anchor, is_input):
        return
    # ``path_end`` retains other users and runs after the folded write.
    present = state.nodes()
    if (
        anchor in present
        and path_end in present
        and state.degree(path_end) > 0
        and not any(e.src is anchor for e in state.in_edges(path_end))
    ):
        state.add_nedge(anchor, path_end, Memlet())


def nodes_between(state: SDFGState, subgraph_nodes: Iterable[nodes.Node]) -> list[nodes.Node]:
    """Nodes outside ``subgraph_nodes`` on a leave-and-return path; adding them closes a nesting cycle."""
    inside = set(subgraph_nodes)

    def reach(edges_of, end_of) -> set[nodes.Node]:
        seen: set[nodes.Node] = set()
        pending = list(inside)
        while pending:
            for edge in edges_of(pending.pop()):
                if end_of(edge) not in seen:
                    seen.add(end_of(edge))
                    pending.append(end_of(edge))
        return seen

    between = (reach(state.out_edges, lambda e: e.dst) & reach(state.in_edges, lambda e: e.src)) - inside
    return [node for node in state.nodes() if node in between]


def split_shared_access_nodes(state: SDFGState, members: Collection[nodes.Node]) -> None:
    """Give each top-level access node feeding outside code an outside twin so the nest can write through its output."""
    member_set = set(members)
    for node in [n for n in members if isinstance(n, nodes.AccessNode) and state.entry_node(n) is None]:
        leaving = [
            e for e in state.out_edges(node) if e.dst not in member_set and not isinstance(e.dst, nodes.AccessNode)
        ]
        if not leaving:
            continue
        twin = state.add_access(node.data)
        state.add_edge(node, None, twin, None, Memlet.from_array(node.data, state.sdfg.arrays[node.data]))
        for e in leaving:
            state.add_edge(twin, e.src_conn, e.dst, e.dst_conn, e.data)
            state.remove_edge(e)


def nest_state_subgraph(
    sdfg: SDFG,
    state: SDFGState,
    subgraph: SubgraphView,
    name: str | None = None,
    bound_inside: AbstractSet[str] = frozenset(),
) -> nodes.NestedSDFG:
    """Nest a state subgraph in place, including leave-and-return cycle nodes; returns the NestedSDFG node."""
    if state.sdfg != sdfg:
        raise KeyError("State does not belong to given SDFG")
    if subgraph is not state and subgraph.graph is not state:
        raise KeyError("Subgraph does not belong to given state")

    # Include outside nodes on leave-and-return paths so the nest does not form a cycle with them.
    if subgraph is not state:
        between = nodes_between(state, subgraph.nodes())
        if between:
            subgraph = SubgraphView(state, [*subgraph.nodes(), *between])
        split_shared_access_nodes(state, subgraph.nodes())

    # Find the top-level scope
    scope_tree = state.scope_tree()
    scope_dict = state.scope_dict()
    scope_dict_children = state.scope_children()
    top_scopenode = -1  # Initialized to -1 since "None" already means top-level

    members = set(subgraph.nodes())
    for node in subgraph.nodes():
        if node not in scope_dict:
            raise KeyError("Node not found in state")

        # If scope entry/exit, ensure entire scope is in subgraph
        if isinstance(node, nodes.EntryNode):
            scope_nodes = scope_dict_children[node]
            if any(n not in members for n in scope_nodes):
                raise ValueError("Subgraph contains partial scopes (entry)")
        elif isinstance(node, nodes.ExitNode):
            entry = state.entry_node(node)
            scope_nodes = scope_dict_children[entry] + [entry]
            if any(n not in members for n in scope_nodes):
                raise ValueError("Subgraph contains partial scopes (exit)")

        scope_node = scope_dict[node]
        if scope_node not in members:
            if top_scopenode != -1 and top_scopenode != scope_node:
                raise ValueError("Subgraph is contained in more than one scope")
            top_scopenode = scope_node

    scope = scope_tree[top_scopenode]
    ###

    # Consolidate top-scope edges only; a top-level subgraph matches no state.
    if scope.entry is not None:
        utils.consolidate_edges(sdfg, scope)
    snodes = subgraph.nodes()

    # Collect inputs and outputs of the nested SDFG
    inputs: list[MultiConnectorEdge] = []
    outputs: list[MultiConnectorEdge] = []
    for node in snodes:
        inputs.extend(edge for edge in state.in_edges(node) if edge.src not in members)
        outputs.extend(edge for edge in state.out_edges(node) if edge.dst not in members)

    # Ordered dicts as sets for deterministic descriptor/connector insertion independent of PYTHONHASHSEED.
    data_in_subgraph = dict.fromkeys(n.data for n in subgraph.nodes() if isinstance(n, nodes.AccessNode))
    # Collect outside occurrences only for the candidate names (avoids scanning the whole SDFG).
    wanted = {dname for dname in data_in_subgraph if sdfg.arrays[dname].transient}

    subgraph_edge_ids = {id(e) for e in subgraph.edges()}
    subgraph_node_set = dict.fromkeys(subgraph.nodes())  # hoisted: membership below else rebuilt per scanned node
    other_nodes = {}
    # Scan states lazily; most candidates stop at the first match.
    for s in sdfg.states():
        if len(other_nodes) == len(wanted):
            break  # Every name already has an outside occurrence; stop scanning.
        for n in s.nodes():
            if isinstance(n, nodes.AccessNode) and n.data in wanted and n not in subgraph_node_set:
                other_nodes[n.data] = None
        for e in s.edges():
            dname = e.data.data
            if (
                dname in wanted
                and isinstance(e.src, nodes.CodeNode)
                and isinstance(e.dst, nodes.CodeNode)
                and id(e) not in subgraph_edge_ids
            ):
                other_nodes[dname] = None

    subgraph_transients = {}
    # Use module alias ``dname``; ``data`` is imported under that name above.
    for dname in data_in_subgraph:
        if dname in wanted and dname not in other_nodes:
            subgraph_transients[dname] = None

    # Boundary memlets must name the parent container; re-anchor inner-renamed containers on the outside AccessNode.
    # Widen only when other_subset gives the outer slice.
    outer_ends = []
    for e in inputs:
        if e.data.data is not None:
            path = state.memlet_path(e)
            outer_ends.append((e, path[0].src, path[: path.index(e) + 1], True))
    for e in outputs:
        if e.data.data is not None:
            path = state.memlet_path(e)
            outer_ends.append((e, path[-1].dst, path[path.index(e) :], False))
    for boundary_edge, outer_node, outer_path, is_input in outer_ends:
        inner_name = boundary_edge.data.data
        if inner_name not in subgraph_transients:
            continue
        if not isinstance(outer_node, nodes.AccessNode):
            continue
        if boundary_edge.data.other_subset is not None:
            for edge in outer_path:
                memlet = edge.data
                if memlet.data == inner_name and memlet.other_subset is not None:
                    memlet.data, memlet.subset, memlet.other_subset = (
                        outer_node.data,
                        memlet.other_subset,
                        memlet.subset,
                    )
                    memlet._is_data_src = is_input
            continue
        outer_desc = sdfg.arrays[outer_node.data]
        if outer_desc.total_size != 1 or boundary_edge.data.subset.num_elements() != 1:
            continue
        boundary_edge.data.data = outer_node.data
        boundary_edge.data.subset = Range.from_array(outer_desc)

    # Collect data referenced by access nodes inside the subgraph.
    input_arrays = {}
    output_arrays = {}
    # A copy memlet naming the other endpoint belongs to that endpoint's interface.
    carried = {id(e.dst) for e in inputs if e.data.data == getattr(e.dst, "data", None) and e.data.data is not None} | {
        id(e.src) for e in outputs if e.data.data == getattr(e.src, "data", None) and e.data.data is not None
    }
    for node in subgraph.nodes():
        if isinstance(node, nodes.AccessNode) and node.data not in subgraph_transients:
            if id(node) in carried:
                continue
            if node.has_reads(state):
                input_arrays[node.data] = None
            if node.has_writes(state):
                output_arrays[node.data] = utils.data_in_edges(state, node)[0].data.wcr
    # One connector per (container, direction); a second interface would leave writebacks unordered.
    for edge in inputs:
        input_arrays.pop(edge.data.data, None)
    for edge in outputs:
        output_arrays.pop(edge.data.data, None)

    # Create the nested SDFG
    nsdfg = SDFG(name or "nested_" + state.label)

    # Declare scope symbols with their real types before descriptors; only names the moved nodes/containers use.
    state_symbols = state.symbols_defined_at_state()
    symbols_at_top = state.symbols_defined_at(top_scopenode, state_symbols=state_symbols)
    if isinstance(top_scopenode, nodes.EntryNode):
        symbols_at_top.update(top_scopenode.new_symbols(sdfg, state, symbols_at_top))
    used_symbols = StateSubgraphView(state, subgraph.nodes()).used_symbols(all_symbols=False)
    nested_data = {n.data for n in subgraph.nodes() if isinstance(n, nodes.AccessNode)}
    nested_data |= {e.data.data for e in [*inputs, *outputs] if e.data.data is not None}
    used_symbols |= {str(s) for name in nested_data for s in sdfg.arrays[name].free_symbols}
    # Scope-bound names stay scope-bound; outer scope names are mapped, never globally declared.
    inner_bound: set[str] = set(bound_inside)
    for _node in subgraph.nodes():
        if isinstance(_node, nodes.EntryNode):
            inner_bound |= _node.new_symbol_names(sdfg, state)
    outer_scope_names = {
        v for v in set(state_symbols) | set(symbols_at_top) if v not in sdfg.symbols and v not in sdfg.arrays
    }
    nest_bound = inner_bound | outer_scope_names
    # Preserve symbol order; scope-bound names remain mapped. The nest derives its facts from the state around it.
    for v in dict.fromkeys([*symbols_at_top, *sdfg.symbols]):
        if v in nsdfg.symbols or v in nest_bound or v not in used_symbols:
            continue
        if v not in sdfg.symbols:
            continue
        nsdfg.add_symbol(v, sdfg.symbols[v])

    # Copy transient descriptors into the nest so no descriptor object is shared across SDFGs.
    for name in subgraph_transients:
        nsdfg.add_datadesc(name, copy.deepcopy(sdfg.arrays[name]), bound_names=nest_bound)

    # Add non-transient boundary data; union ordered sets, not plain set.
    for name in dict.fromkeys([*input_arrays, *output_arrays]):
        datadesc = copy.deepcopy(sdfg.arrays[name])
        datadesc.transient = False
        nsdfg.add_datadesc(name, datadesc, bound_names=nest_bound)

    def boundary_descriptor(name: str) -> dace.data.Data:
        """View connector becomes a plain array inside the nested SDFG; the parent keeps its ``views`` edge."""
        desc = sdfg.arrays[name]
        datadesc = desc.as_array() if isinstance(desc, dace.data.View) else copy.deepcopy(desc)
        datadesc.transient = False
        return datadesc

    # Connected outside source/sink nodes become global data descriptors in the nest.
    input_names = {}
    output_names = {}
    nested_names: dict[str, str] = {name: name for name in [*input_arrays, *output_arrays]}
    for edge in inputs:
        if edge.data.data is None:  # Skip edges with an empty memlet
            continue
        name = edge.data.data
        if name not in nested_names:
            nested_names[name] = nsdfg.add_datadesc(
                name, boundary_descriptor(name), find_new_name=True, bound_names=nest_bound
            )
        new_name = nested_names[name]
        input_names[edge] = new_name
    for edge in outputs:
        if edge.data.data is None:  # Skip edges with an empty memlet
            continue
        name = edge.data.data
        if name not in nested_names:
            nested_names[name] = nsdfg.add_datadesc(
                name, boundary_descriptor(name), find_new_name=True, bound_names=nest_bound
            )
        new_name = nested_names[name]
        output_names[edge] = new_name
    ###################

    # Add constants to the nest, declared as in the parent.
    enclosing = [sdfg]
    while enclosing[-1].parent_sdfg is not None:
        enclosing.append(enclosing[-1].parent_sdfg)
    for parent in reversed(enclosing):
        for cstname, (csttype, cstval) in parent.constants_prop.items():
            nsdfg.add_constant(cstname, cstval, copy.deepcopy(csttype))

    # Create nested state
    nstate = nsdfg.add_state()

    # Add subgraph nodes and edges to nested state
    nstate.add_nodes_from(subgraph.nodes())
    for e in subgraph.edges():
        nstate.add_edge(e.src, e.src_conn, e.dst, e.dst_conn, copy.deepcopy(e.data))

    # Modify nested SDFG parents in subgraph
    for node in subgraph.nodes():
        if isinstance(node, nodes.NestedSDFG):
            node.sdfg.parent = nstate
            node.sdfg.parent_sdfg = nsdfg
            node.sdfg.parent_nsdfg_node = node

    def is_the_connector(end: nodes.Node, memlet: Memlet, name: str) -> bool:
        """Whether ``end``, the moved end of a boundary edge, is ``name`` at the elements the edge carries. An edge that
        copies some elements of a container onto others of it (``a[k, :] = a[r, :]``) is still a copy inside."""
        moves = memlet.other_subset is not None and memlet.other_subset != memlet.subset
        return isinstance(end, nodes.AccessNode) and end.data == name and not moves

    # Add access nodes and edges with the outer names their memlet trees used.
    edges_to_rename = []
    for edge, name in input_names.items():
        if is_the_connector(edge.dst, edge.data, name):
            continue
        node = nstate.add_read(name)
        new_edge = copy.deepcopy(edge.data)
        new_edge.data = name
        edges_to_rename.append((nstate.add_edge(node, None, edge.dst, edge.dst_conn, new_edge), edge.data.data))
    for edge, name in output_names.items():
        # A connector's own access node already writes it; skip a redundant name->name copy.
        if is_the_connector(edge.src, edge.data, name):
            continue
        node = nstate.add_write(name)
        new_edge = copy.deepcopy(edge.data)
        new_edge.data = name
        edges_to_rename.append((nstate.add_edge(edge.src, edge.src_conn, node, None, new_edge), edge.data.data))
    # Drop nodes whose edges all crossed the boundary; the connector already is that container inside.
    for node in subgraph.nodes():
        if isinstance(node, nodes.AccessNode) and nstate.degree(node) == 0:
            nstate.remove_node(node)

    # Rename memlet paths inside nested SDFG to the nested data names
    for new_edge, outer_name in edges_to_rename:
        for edge in nstate.memlet_tree(new_edge):
            # Preserve empty-memlet ordering edges; do not stamp data on them.
            if edge.data.is_empty():
                continue
            # A copy memlet named for its other end keeps that name and subset.
            if edge.data.data != outer_name and edge is not new_edge:
                continue
            edge.data.data = new_edge.data.data
            # Bare whole-container memlets need an explicit subset for validation.
            if edge.data.subset is None:
                edge.data.subset = Range.from_array(nsdfg.arrays[edge.data.data])

    # Add nested SDFG node to the input state
    nested_inputs = dict.fromkeys(sorted({*input_names.values(), *input_arrays}))
    nested_outputs = dict.fromkeys(sorted({*output_names.values(), *output_arrays}))
    nested_sdfg = state.add_nested_sdfg(
        nsdfg,
        nested_inputs,
        nested_outputs,
        bound_inside=bound_inside,
        # Declare boundary-only scope symbols at their scope-defined type.
        defined_symbols={**sdfg.symbols, **state_symbols, **symbols_at_top},
    )
    required_symbols = OrderedSet(nsdfg.used_symbols(False))
    for name in nested_inputs.keys() | nested_outputs.keys():
        required_symbols.update(str(symbol) for symbol in nsdfg.arrays[name].free_symbols)
    nested_sdfg.symbol_mapping = {
        name: value for name, value in nested_sdfg.symbol_mapping.items() if name in required_symbols
    }

    # Keep the claiming boundary edge per nested connector so later folds can widen and strip scope plumbing.
    reconnected_in: dict[str, MultiConnectorEdge] = {}
    reconnected_out: dict[str, MultiConnectorEdge] = {}
    # Preserve every empty-memlet ordering edge; collect all, not just the last.
    empty_inputs = []
    empty_outputs = []
    for edge in inputs:
        if edge.data.data is None:
            empty_inputs.append(edge)
            continue

        name = input_names[edge]
        if name in reconnected_in:
            drop_folded_boundary_edge(sdfg, state, edge, reconnected_in[name], nested_sdfg, True)
            continue
        data = Memlet.from_array(edge.data.data, sdfg.arrays[edge.data.data])
        state.add_edge(edge.src, edge.src_conn, nested_sdfg, name, data)
        reconnected_in[name] = edge

    for edge in outputs:
        if edge.data.data is None:
            empty_outputs.append(edge)
            continue

        name = output_names[edge]
        if name in reconnected_out:
            drop_folded_boundary_edge(sdfg, state, edge, reconnected_out[name], nested_sdfg, False)
            continue
        data = Memlet.from_array(edge.data.data, sdfg.arrays[edge.data.data])
        data.wcr = edge.data.wcr
        # Keep partial boundary write subsets so offloader cannot skip copy-in.
        data.dynamic = edge.data.dynamic or edge.data.subset != data.subset
        state.add_edge(nested_sdfg, name, edge.dst, edge.dst_conn, data)
        reconnected_out[name] = edge

    # Connect access nodes to internal input/output data as necessary
    entry = scope.entry
    exit = scope.exit
    for name in input_arrays:
        node = state.add_read(name)
        if entry is not None:
            state.add_nedge(entry, node, Memlet())
        state.add_edge(node, None, nested_sdfg, name, Memlet.from_array(name, sdfg.arrays[name]))
    for name, wcr in output_arrays.items():
        node = state.add_write(name)
        if exit is not None:
            state.add_nedge(node, exit, Memlet())
        state.add_edge(nested_sdfg, name, node, None, Memlet(data=name, wcr=wcr, dynamic=True))

    # Keeps every ordering edge across the subgraph boundary, with or without data edges.
    for edge in empty_inputs:
        if isinstance(edge.src, nodes.CodeNode):
            state.add_order(edge.src, nested_sdfg)
        else:
            state.add_edge(edge.src, edge.src_conn, nested_sdfg, None, Memlet())
    for edge in empty_outputs:
        if isinstance(edge.dst, nodes.CodeNode):
            state.add_order(nested_sdfg, edge.dst)
        else:
            state.add_edge(nested_sdfg, None, edge.dst, edge.dst_conn, Memlet())

    # Remove subgraph nodes from graph
    state.remove_nodes_from(subgraph.nodes())

    # Remove only subgraph-local transients from the parent; keep descriptors still used elsewhere.
    for transient in (t for t in subgraph_transients if t not in other_nodes):
        sdfg.remove_data(transient, validate=False)

    # Deduplicate newly isolated nodes and guard membership after folded-path removal.
    present = dict.fromkeys(state.nodes())
    for node in dict.fromkeys([*(edge.src for edge in inputs), *(edge.dst for edge in outputs)]):
        if node in present and state.degree(node) == 0:
            state.remove_node(node)

    return nested_sdfg


def state_fission(
    subgraph: graph.SubgraphView,
    label: str | None = None,
    allow_isolated_nodes: bool = True,
) -> SDFGState:
    """Split ``state`` before itself so ``subgraph`` and dependencies are in the new top state."""
    state: SDFGState = subgraph.graph
    sdfg: SDFG = state.sdfg

    # Scopes cannot be split; include every containing top-level scope node.
    initial_first_nodes: OrderedSet[nodes.Node] = OrderedSet()
    scope_dict = state.scope_dict()
    for node in subgraph.nodes():
        containing_scope = scope_dict[node]

        if node in initial_first_nodes:
            continue  # Already added by a previous node.

        elif isinstance(node, nodes.EntryNode):
            # Keep the whole map body in the first state; ExitNode handling follows the scope.
            initial_first_nodes.update(state.scope_subgraph(node).nodes())

        elif containing_scope is None:
            initial_first_nodes.add(node)  # Global node just add it.

        else:
            # Note at global scope, find the top most scope node and add the defining subgraph.
            while scope_dict[containing_scope] is not None:
                containing_scope = scope_dict[containing_scope]
            top_entry_node = containing_scope
            initial_first_nodes.update(state.scope_subgraph(top_entry_node).nodes())

    # Notes that should end up in the first state.
    first_nodes: OrderedSet[nodes.Node] = OrderedSet()
    for node in initial_first_nodes:
        utils.find_upstream_nodes(
            node_to_start=node,
            state=state,
            seen=first_nodes,  # Inplace update.
        )

    # Only memlets starting at an AccessNode can be split; extend first_nodes to its boundary.
    nodes_to_scan: list[nodes.Node] = list(first_nodes)
    boundary_nodes: OrderedSet[nodes.Node] = OrderedSet()
    pure_first_nodes: OrderedSet[nodes.Node] = OrderedSet()

    while len(nodes_to_scan) > 0:
        node_to_scan = nodes_to_scan.pop()
        non_first_state_consumer = [
            oedge.dst
            for oedge in state.out_edges(node_to_scan)
            if (oedge.dst not in first_nodes) and (not oedge.data.is_empty())
        ]

        if len(non_first_state_consumer) == 0:
            # No consumers outside first_nodes: node is pure.
            assert node_to_scan in first_nodes
            pure_first_nodes.add(node_to_scan)
            boundary_nodes.discard(node_to_scan)

        elif isinstance(node_to_scan, nodes.AccessNode) and (not isinstance(node_to_scan.desc(sdfg), data.View)):
            # Consumer outside first state but node is non-view AccessNode: it qualifies as boundary.
            assert node_to_scan in first_nodes
            boundary_nodes.add(node_to_scan)

        else:
            # Non-boundary node with outside consumers: include its consumers and producers in first state.
            new_first_nodes: OrderedSet[nodes.Node] = OrderedSet()
            for new_first_state_node_seed in non_first_state_consumer:
                utils.find_upstream_nodes(
                    node_to_start=new_first_state_node_seed,
                    state=state,
                    seen=new_first_nodes,  # Inplace update!
                )

            # Reclassify included nodes as boundary or pure.
            boundary_nodes.difference_update(new_first_nodes)
            nodes_to_scan.extend(new_first_nodes)
            first_nodes.update(new_first_nodes)

    # Ensure that all dependencies are assigned to the first state.
    assert len(first_nodes) >= 1
    assert all(all(iedge.src in first_nodes for iedge in state.in_edges(first_node)) for first_node in first_nodes)
    assert all(all(iedge.src in first_nodes for iedge in state.in_edges(bnode)) for bnode in boundary_nodes)
    assert boundary_nodes.isdisjoint(pure_first_nodes)
    assert set(boundary_nodes | pure_first_nodes) == set(first_nodes)

    if len(first_nodes) == 1:
        warnings.warn(
            f"While splitting `{state.label}` the supplied `subgraph` leads to isolated nodes in the first state"
            + (", that will be removed." if not allow_isolated_nodes else ".")
        )

    # The new state must be first/top even when subgraph covers the whole state; relocate rather than reuse.
    second_state = state
    parent_graph = state.parent_graph
    was_start = (
        parent_graph.in_degree(state) == 0 or parent_graph._start_block is not None
    ) and parent_graph.start_block is state
    first_state = parent_graph.add_state_before(state, label=label, is_start_block=was_start)

    # Map original nodes to first-state nodes: pure shared, boundary copied; preserve node order for determinism.
    first_nodes_map: dict[nodes.Node, nodes.Node] = {
        node: (node if node in pure_first_nodes else copy.deepcopy(node))
        for node in state.nodes()
        if node in first_nodes
    }

    # Save the edges that we have to copy.
    subgraph_to_copy = graph.SubgraphView(second_state, first_nodes)
    edges_to_copy = list(subgraph_to_copy.edges())

    # Move nodes to the second state after adding; detaching releases nothing.
    first_state.add_nodes_from(first_nodes_map.values())
    for node in pure_first_nodes:
        second_state.detach_node(node)

    # Now recreate the edge structure in the first state based on the first state.
    for original_edge in edges_to_copy:
        first_state.add_edge(
            first_nodes_map[original_edge.src],
            original_edge.src_conn,
            first_nodes_map[original_edge.dst],
            original_edge.dst_conn,
            original_edge.data,
        )

    # Clear outgoing connectors of boundary nodes in first state and incoming in second.
    for second_state_boundary_node in boundary_nodes:
        first_state_boundary_node = first_nodes_map[second_state_boundary_node]
        # Drop data in-edges into boundary nodes; keep empty-memlet ordering and first-state copy handling.
        for iedge in list(second_state.in_edges(second_state_boundary_node)):
            if not iedge.data.is_empty() and iedge.src in boundary_nodes:
                second_state.remove_edge(iedge)
        assert all(iedge.data.is_empty() for iedge in second_state.in_edges(second_state_boundary_node))
        first_state_boundary_node._out_connectors.clear()
        second_state_boundary_node._in_connectors.clear()

    # Remove isolated nodes.
    if not allow_isolated_nodes:
        warning_was_issued = False
        for state_to_clean in [first_state, second_state]:
            for node in list(state_to_clean.nodes()):
                # This is how the validation defines isolated.
                if isinstance(node, nodes.CodeNode):
                    continue
                elif state_to_clean.degree(node) == 0:
                    if (not warning_was_issued) and (state_to_clean is second_state):
                        # Avoid expensive isolated-node warning scan in second state.
                        warnings.warn(
                            f"While splitting state `{state.label}` some nodes in the original state, got isolated and are now deleted."
                        )
                        warning_was_issued = True
                    state_to_clean.remove_node(node)

    return first_state


def ordering_edge(state: SDFGState, edge: MultiConnectorEdge[Memlet]) -> bool:
    """Whether ``edge`` into a nested SDFG only orders a real source first (empty edge or written access)."""
    if not edge.data.is_empty() or edge.dst_conn is not None:
        return False
    return not isinstance(edge.src, nodes.AccessNode) or state.in_degree(edge.src) > 0


def isolate_nested_sdfg(
    state: SDFGState,
    nsdfg_node: nodes.NestedSDFG | nodes.LibraryNode,
    test_if_applicable: bool = False,
) -> tuple[SDFGState, SDFGState, SDFGState] | bool:
    """Split ``state`` into pre/middle/post states around ``nested_sdfg``; optionally only test applicability."""

    # Isolate only at global scope; a map scope cannot be split.
    if state.entry_node(nsdfg_node) is not None:
        if test_if_applicable:
            return False
        raise ValueError(f'Cannot isolate NestedSDFG "{nsdfg_node}" because it is within a scope.')

    # Middle-state nodes: nested SDFG inputs/outputs and the nested SDFG itself.
    middle_nodes: OrderedSet[nodes.Node] = OrderedSet((nsdfg_node,))
    for iedge in state.in_edges(nsdfg_node):
        if ordering_edge(state, iedge):
            continue  # its source runs in the pre state
        if (not isinstance(iedge.src, nodes.AccessNode)) or isinstance(iedge.src.desc(state.sdfg), data.View):
            if test_if_applicable:
                return False
            raise ValueError("Can only split if the inputs to the nested SDFG are AccessNodes to non view data.")
        middle_nodes.add(iedge.src)
    for oedge in state.out_edges(nsdfg_node):
        # Require one incoming edge per output node; multiple writers would duplicate memory writes.
        if (
            (not all(iedge.src is nsdfg_node for iedge in state.in_edges(oedge.dst)))
            or (not isinstance(oedge.dst, nodes.AccessNode))
            or isinstance(oedge.dst.desc(state.sdfg), data.View)
        ):
            if test_if_applicable:
                return False
            raise ValueError(
                "Can only split if the out to the nested SDFG are AccessNodes to non view data and the AccessNodes are only connected to the nested SDFG."
            )
        middle_nodes.add(oedge.dst)

    # Pre-state nodes: backward walk from inputs, plus same-data writers in separate subgraphs; exclude middle outputs.
    data_writers: dict[str, list[nodes.AccessNode]] = {}
    for n in state.nodes():
        if isinstance(n, nodes.AccessNode) and state.in_degree(n) != 0 and n not in middle_nodes:
            data_writers.setdefault(n.data, []).append(n)

    # Forward successors of the nested SDFG stay in post; real output ordering overrides same-array name heuristics.
    forward_from_nsdfg: OrderedSet[nodes.Node] = OrderedSet()
    fwd_stack: list[nodes.Node] = [oedge.dst for oedge in state.out_edges(nsdfg_node)]
    while fwd_stack:
        fnode = fwd_stack.pop()
        if fnode in forward_from_nsdfg:
            continue
        forward_from_nsdfg.add(fnode)
        fwd_stack.extend(oedge.dst for oedge in state.out_edges(fnode))

    # Exclude forward writers reachable from a pre-read node; writing in pre would precede its reads.
    downstream: dict[nodes.AccessNode, set[nodes.Node]] = {}

    def overwrites_after(read: nodes.AccessNode, writer: nodes.AccessNode) -> bool:
        if read not in downstream:
            reached: set[nodes.Node] = set()
            stack = [oedge.dst for oedge in state.out_edges(read)]
            while stack:
                node = stack.pop()
                if node not in reached:
                    reached.add(node)
                    stack.extend(oedge.dst for oedge in state.out_edges(node))
            downstream[read] = reached
        return writer in downstream[read]

    pre_nodes: OrderedSet[nodes.Node] = OrderedSet()
    to_visit: list[nodes.Node] = []
    for iedge in state.in_edges(nsdfg_node):
        if ordering_edge(state, iedge):
            to_visit.append(iedge.src)
            continue
        input_node: nodes.AccessNode = iedge.src
        assert isinstance(input_node, nodes.AccessNode)
        if state.in_degree(input_node) != 0:
            to_visit.append(input_node)
        to_visit.extend(
            other_writer
            for other_writer in data_writers.get(input_node.data, ())
            if other_writer is not input_node
            and other_writer not in forward_from_nsdfg
            and not overwrites_after(input_node, other_writer)
        )
    visited: OrderedSet[nodes.Node] = OrderedSet()
    while len(to_visit) > 0:
        node_to_process = to_visit.pop()
        if node_to_process in visited:
            continue
        visited.add(node_to_process)
        pre_nodes.add(node_to_process)
        to_visit.extend(iedge.src for iedge in state.in_edges(node_to_process))
        if isinstance(node_to_process, nodes.AccessNode):
            to_visit.extend(
                other_writer
                for other_writer in data_writers.get(node_to_process.data, ())
                if other_writer is not node_to_process
                and other_writer not in visited
                and other_writer not in forward_from_nsdfg
                and not overwrites_after(node_to_process, other_writer)
            )

    # Move output producers into pre only when all producers are in pre; keep accumulated outputs with the nest.
    for node in list(pre_nodes):
        if not isinstance(node, nodes.AccessNode):
            pre_nodes.update(
                oedge.dst
                for oedge in state.out_edges(node)
                if isinstance(oedge.dst, nodes.AccessNode)
                and oedge.dst not in middle_nodes
                and all(iedge.src in pre_nodes for iedge in state.in_edges(oedge.dst))
                and all(iedge.data.wcr is None for iedge in state.in_edges(oedge.dst))
            )

    # Post-state nodes are everything not assigned to another set.
    post_nodes: OrderedSet[nodes.Node] = OrderedSet(
        node for node in state.nodes() if (node not in pre_nodes) and (node not in middle_nodes)
    )

    # Also pull in read dependencies from incoming edges; their writes stay where they are.
    replicated: set[nodes.Node] = set()
    if len(post_nodes) != 0:
        for pnode in post_nodes.copy():
            for iedge in state.in_edges(pnode):
                node: nodes.Node = iedge.src
                # The state order runs every pre node first
                if iedge.data.is_empty() and node in pre_nodes:
                    continue
                if (
                    node in pre_nodes
                    and not isinstance(node, nodes.AccessNode)
                    and not iedge.data.is_empty()
                    and iedge.data.wcr is None
                    and isinstance(pnode, nodes.AccessNode)
                    and not isinstance(pnode.desc(state.sdfg), data.View)
                    and all(e.src in pre_nodes or e.src in forward_from_nsdfg for e in state.in_edges(pnode))
                ):
                    # Other writers run after the isolated node, so this write must land first either way.
                    pre_nodes.add(pnode)
                    continue
                if node not in post_nodes:
                    if (not isinstance(node, nodes.AccessNode)) or isinstance(node.desc(state.sdfg), data.View):
                        if test_if_applicable:
                            return False
                        raise ValueError("Can not replicate non non-View AccessNodes into the post state.")
                    post_nodes.add(node)
                    replicated.add(node)

    # Refuse if replicating a read into post loses ordering against a post overwrite.
    def reaches_in_post(source: nodes.Node, target: nodes.Node) -> bool:
        seen: set[nodes.Node] = set()
        stack = [source]
        while stack:
            node = stack.pop()
            if node is target:
                return True
            if node not in seen:
                seen.add(node)
                stack.extend(oedge.dst for oedge in state.out_edges(node) if oedge.dst in post_nodes)
        return False

    for read in post_nodes:
        if not isinstance(read, nodes.AccessNode) or (read not in middle_nodes and read not in pre_nodes):
            continue
        readers = [oedge.dst for oedge in state.out_edges(read) if oedge.dst in post_nodes]
        for writer in data_writers.get(read.data, ()):
            if writer in post_nodes and overwrites_after(read, writer):
                if any(not reaches_in_post(reader, writer) for reader in readers):
                    if test_if_applicable:
                        return False
                    raise ValueError(
                        f'Cannot isolate NestedSDFG "{nsdfg_node}": a read of "{read.data}" would lose its ordering '
                        "before an overwrite of it."
                    )

    if test_if_applicable:
        return True

    # Keep the larger part in the original state and move only the smaller part plus middle.
    parent_graph = state.parent_graph
    # Only a source or explicit start block can be the start block.
    was_start = (
        parent_graph.in_degree(state) == 0 or parent_graph._start_block is not None
    ) and parent_graph.start_block is state
    label = state.label or None
    if len(post_nodes) >= len(pre_nodes):
        middle_state = parent_graph.add_state_before(
            state=state, label=label and label + "_nsdfg_state", is_start_block=was_start
        )
        pre_state = parent_graph.add_state_before(
            state=middle_state, label=label and label + "_pre_state", is_start_block=was_start
        )
        post_state, kept = state, post_nodes
    else:
        pre_state, kept = state, pre_nodes
        middle_state = parent_graph.add_state_after(state=state, label=label and label + "_nsdfg_state")
        post_state = parent_graph.add_state_after(state=middle_state, label=label and label + "_post_state")

    # Move node to first other state that takes it, copy for further states and stayers; only staying edges copy.
    moved: set[nodes.Node] = set()
    for target, members in ((pre_state, pre_nodes), (middle_state, middle_nodes), (post_state, post_nodes)):
        if target is state:
            continue
        old_to_new: dict[nodes.Node, nodes.Node] = {}
        for node in members:
            if node in kept or node in moved:
                old_to_new[node] = copy.deepcopy(node)
            else:
                old_to_new[node] = node
                moved.add(node)
            target.add_node(old_to_new[node])
        for node in members:
            for edge in state.in_edges(node):
                if edge.src not in members or (target is post_state and node in replicated):
                    continue
                memlet = copy.deepcopy(edge.data) if edge.src in kept and node in kept else edge.data
                target.add_edge(old_to_new[edge.src], edge.src_conn, old_to_new[node], edge.dst_conn, memlet)

    # What stays is the kept part; removing the rest drops its edges with it. At once: the order through one removed
    # node would otherwise be handed to the next node to remove.
    state.remove_nodes_from([node for node in state.nodes() if node not in kept])
    if post_state is state:
        # A replicated token went with the code it ordered when that code moved out
        for node in (n for n in replicated if n in state):
            for edge in list(state.in_edges(node)):
                state.remove_edge(edge)
    return (pre_state, middle_state, post_state)


def _get_internal_subset(
    internal_memlet: Memlet, external_memlet: Memlet, use_src_subset: bool = False, use_dst_subset: bool = False
) -> tuple[subsets.Subset, bool]:
    """
    Determines the internal memlet's subset to use based on the external memlet and the flags.

    :param internal_memlet: The internal memlet (inside nested SDFG).
    :param external_memlet: The external memlet before modification.
    :param use_src_subset: If both sides of the memlet refer to the same array, prefer source subset.
    :param use_dst_subset: If both sides of the memlet refer to the same array, prefer destination subset.
    :return: The internal subset to use and a boolean indicating if the ``other_subset`` field was used.
    """
    if not use_src_subset and not use_dst_subset:
        if internal_memlet.data != external_memlet.data and internal_memlet.other_subset is not None:
            return internal_memlet.other_subset, True
        return internal_memlet.subset, False
    if use_src_subset and use_dst_subset:
        raise ValueError("Source and destination subsets cannot be specified at the same time")
    if use_src_subset and internal_memlet.src_subset is not None:
        return internal_memlet.src_subset, not internal_memlet._is_data_src
    if use_dst_subset and internal_memlet.dst_subset is not None:
        return internal_memlet.dst_subset, internal_memlet._is_data_src
    return internal_memlet.subset, False


def window_as_counted(window: Memlet, inner: data.Data, outer: data.Data) -> Memlet:
    """``window`` of the container ``outer`` that a connector described by ``inner`` reads, with the steps its inside
    does not count in removed: where ``inner`` keeps the stride of ``outer``, ``x[2 * i]`` over ``A[0:N:2]`` carries the
    step already, and ``x[i]`` is element ``i`` of ``A`` from the start of the window on."""
    ranges = list(window.subset.ndrange())
    if all((step == 1) == True for _, _, step in ranges):
        return window
    if not isinstance(inner, data.Array) or not isinstance(outer, data.Array):
        return window
    kept = list(range(len(ranges)))
    if len(inner.shape) != len(kept):
        kept = [d for d, extent in enumerate(window.subset.size()) if extent != 1]
    if len(inner.shape) != len(kept):
        return window
    for dim, stride in zip(kept, inner.strides):
        begin, end, step = ranges[dim]
        if (step == 1) != True and symbolic.equal(stride, outer.strides[dim]) is True:
            ranges[dim] = (begin, end, 1)
    result = copy.deepcopy(window)
    result.subset = subsets.Range(ranges)
    return result


def unsqueeze_memlet(
    internal_memlet: Memlet,
    external_memlet: Memlet,
    use_src_subset: bool = False,
    use_dst_subset: bool = False,
    internal_offset: tuple[int] = None,
    external_offset: tuple[int] = None,
    return_dims: bool = False,
) -> Memlet | list[int]:
    """Unsqueezes and offsets a memlet, as per the semantics of nested SDFGs.
    Generally, this function is the inverse of the array narrowing rules found in languages such as Python
    (specifically in frameworks such as NumPy or PyTorch) and FORTRAN. Element ``k`` of a window ``A[b:e:s]`` is
    ``A[b + k * s]``; a window whose inside counts in elements of ``A`` goes through :func:`window_as_counted` first.

    :param internal_memlet: The internal memlet (inside nested SDFG) before modification.
    :param external_memlet: The external memlet before modification.
    :param use_src_subset: If both sides of the memlet refer to same array, prefer source subset.
    :param use_dst_subset: If both sides of the memlet refer to same array, prefer destination subset.
    :param internal_offset: The internal memlet's data descriptor offset.
    :param external_offset: The external memlet's data descriptor offset.
    :param return_dims: If ``True``, returns the dimensions that were detected as squeezed.
    :return: Offset Memlet to set on the resulting graph, or a list of squeezed dimensions if ``return_dims`` is
             ``True``.
    """
    # We always use external_memlet's subset as the base.
    # We either modify the internal memlet's subset or other_subset. Find out which one to use.
    internal_subset, used_other_subset = _get_internal_subset(
        internal_memlet, external_memlet, use_src_subset, use_dst_subset
    )
    internal_offset = internal_offset or [0] * len(internal_subset)
    external_offset = external_offset or [0] * len(external_memlet.subset)
    internal_subset = internal_subset.offset_new(internal_offset, False)
    result = Memlet.from_memlet(internal_memlet)
    if used_other_subset:
        result.other_subset = result.subset
    result.subset = internal_subset
    to_unsqueeze = []

    shape = external_memlet.subset.size()
    if len(internal_subset) < len(external_memlet.subset):
        ones = [i for i, d in enumerate(shape) if d == 1]
        # Special case: If internal memlet is one element and the top
        # memlet uses all its dimensions, ignore the internal element
        # TODO: There must be a better solution
        if (
            len(internal_subset) == 1
            and ones == list(range(len(shape)))
            and (internal_subset[0] == (0, 0, 1) or internal_subset[0] == 0)
        ):
            to_unsqueeze = ones[1:]
        else:
            to_unsqueeze = ones

        # NOTE: There can be an issue where a unitary dimension wasn't squeezed, e.g., when using the dataflow syntax.
        # In such cases, more ones than necessary will be detected.
        # TODO: Find a better solution
        if len(internal_subset) + len(to_unsqueeze) > len(external_memlet.subset):
            external_subset = external_memlet.subset.offset_new(external_offset, False)
            to_unsqueeze = [i for i, d in enumerate(shape) if d == 1 and external_subset[i] != (0, 0, 1)]
        if len(internal_subset) + len(to_unsqueeze) != len(external_memlet.subset):
            raise NotImplementedError

        result.subset.unsqueeze(to_unsqueeze)
        internal_offset = list(internal_offset)
        for axis in sorted(to_unsqueeze):
            internal_offset.insert(axis, external_offset[axis])
    elif len(internal_subset) > len(external_memlet.subset):
        # Try to squeeze internal memlet
        remaining = result.subset.squeeze()
        if len(result.subset) != len(external_memlet.subset):
            raise ValueError(
                "Unexpected extra dimensions in internal memlet "
                f"while un-squeezing memlet.\nExternal memlet: {external_memlet}\n"
                f"Internal memlet: {internal_memlet}"
            )
        internal_offset = [internal_offset[idx] for idx in range(len(internal_offset)) if idx in remaining]

    external_subset = external_memlet.subset.offset_new(external_offset, False)
    if any((step == 1) != True for _, _, step in external_subset.ndrange()):
        # A single element keeps its own step: there is nothing to stride over
        result.subset = subsets.Range(
            [
                (begin * outer, end * outer, step if begin == end else step * outer)
                for (begin, end, step), (_, _, outer) in zip(result.subset.ndrange(), external_subset.ndrange())
            ]
        )
    result.subset.offset(external_subset, False)
    result.subset.offset(external_offset, True)

    result.data = external_memlet.data
    if use_src_subset:
        result._is_data_src = True
    elif use_dst_subset:
        result._is_data_src = False

    if return_dims:
        return to_unsqueeze
    return result


def replicate_scope(sdfg: SDFG, state: SDFGState, scope: ScopeSubgraphView) -> ScopeSubgraphView:
    """Replicate a scope subgraph within a state, reconnecting external edges to the replica."""
    exit_node = state.exit_node(scope.entry)

    # Replicate internal graph
    new_nodes = []
    new_entry = None
    new_exit = None
    # List, not a set: rename order must stay deterministic run to run.
    to_find_new_names: list[nodes.AccessNode] = []
    # Share one deepcopy memo per clone so scope entry/exit keep one Map/Consume object.
    memo = {}
    # Rename only scope/state-lifetime transients local to and written in the scope; longer lifetimes keep names.
    scope_nodes = OrderedSet(scope.nodes())
    local_lifetimes = (dtypes.AllocationLifetime.Automatic, dtypes.AllocationLifetime.State)
    scope_local: OrderedSet[str] = OrderedSet(
        n.data
        for n in scope_nodes
        if isinstance(n, nodes.AccessNode)
        and n.desc(sdfg).transient
        and n.desc(sdfg).lifetime in local_lifetimes
        and any(e.data is not None and not e.data.is_empty() for e in state.in_edges(n))
    )
    scope_local -= OrderedSet(n.data for n in state.data_nodes() if n not in scope_nodes)
    if scope_local:
        scope_local -= OrderedSet(sdfg.shared_transients(check_toplevel=False))
    for node in scope.nodes():
        node_copy = copy.deepcopy(node, memo)
        if node == scope.entry:
            new_entry = node_copy
        elif node == exit_node:
            new_exit = node_copy

        if isinstance(node, nodes.AccessNode) and node.data in scope_local:
            to_find_new_names.append(node_copy)
        state.add_node(node_copy)
        new_nodes.append(node_copy)

    for edge in scope.edges():
        src = scope.nodes().index(edge.src)
        dst = scope.nodes().index(edge.dst)
        state.add_edge(new_nodes[src], edge.src_conn, new_nodes[dst], edge.dst_conn, copy.deepcopy(edge.data))

    # Reconnect external scope nodes
    for edge in state.in_edges(scope.entry):
        state.add_edge(edge.src, edge.src_conn, new_entry, edge.dst_conn, copy.deepcopy(edge.data))
    for edge in state.out_edges(exit_node):
        state.add_edge(new_exit, edge.src_conn, edge.dst, edge.dst_conn, copy.deepcopy(edge.data))

    # Set the exit node's map to match the entry node
    new_exit.map = new_entry.map

    # Replicate scope-local temporary transients with one new name per container shared by replicas.
    renamed: dict[str, str] = {}
    for node in to_find_new_names:
        desc = node.desc(sdfg)
        old_name = node.data
        new_name = renamed.get(old_name)
        if new_name is None:
            new_name = sdfg.add_datadesc(old_name, copy.deepcopy(desc), find_new_name=True)
            renamed[old_name] = new_name
        node.data = new_name
        for edge in state.all_edges(node):
            for e in state.memlet_tree(edge):
                # Rename only memlets referencing this transient; memlet paths can include unrelated arrays.
                if e.data is None or e.data.data != old_name:
                    continue
                # Skip edges to out-of-scope AccessNodes whose container was not renamed.
                if any(
                    n is not node
                    and isinstance(n, nodes.AccessNode)
                    and n.data == old_name
                    and not any(n is m for m in new_nodes)
                    for n in (e.src, e.dst)
                ):
                    continue
                e.data.data = new_name

    return ScopeSubgraphView(state, new_nodes, new_entry)


def offset_map(state: SDFGState, entry: nodes.MapEntry, dim: int, offset: symbolic.SymbolicType, negative: bool = True):
    """
    Offsets a map parameter and its contents by a value.

    :param state: The state in which the map resides.
    :param entry: The map entry node.
    :param dim: The map dimension to offset.
    :param offset: The value to offset by.
    :param negative: If True, offsets by ``-offset``.
    """
    entry.map.range.offset(offset, negative, indices=[dim])
    param = entry.map.params[dim]
    subgraph = state.scope_subgraph(entry)
    # Offset map param by -offset, contents by +offset and vice versa
    if negative:
        subgraph.replace(param, f"({param} + {offset})")
    else:
        subgraph.replace(param, f"({param} - {offset})")


def split_interstate_edges(cfg: ControlFlowRegion) -> None:
    """
    Splits all inter-state edges into edges with conditions and edges with assignments.
    This procedure helps in nested loop detection.

    :param cfg: The control flow graph to split
    :note: Operates in-place on the graph.
    """
    for cfg in cfg.all_control_flow_regions():
        for e in cfg.edges():
            if e.data.assignments and not e.data.is_unconditional():
                tmpstate = cfg.add_state()
                cfg.add_edge(e.src, tmpstate, InterstateEdge(condition=e.data.condition))
                cfg.add_edge(tmpstate, e.dst, InterstateEdge(assignments=e.data.assignments))
                cfg.remove_edge(e)


def is_symbol_unused(sdfg: SDFG, sym: str) -> bool:
    """
    Checks for uses of symbol in an SDFG, and if there are none returns False.

    :param sdfg: The SDFG to search.
    :param sym: The symbol to test.
    :return: True if the symbol can be removed, False otherwise.
    """
    # TODO: Investigate if this function can be replaced by a call to `used_symbols()`.
    #   See https://github.com/spcl/dace/pull/2080#discussion_r2226418881
    for desc in sdfg.arrays.values():
        if sym in map(str, desc.free_symbols):
            return False
    for state in sdfg.states():
        if sym in state.free_symbols:
            return False
    for e in sdfg.all_interstate_edges():
        if sym in e.data.free_symbols:
            return False

    # Not found, symbol can be removed
    return True


def are_subsets_contiguous(
    subset_a: subsets.Subset,
    subset_b: subsets.Subset,
    dim: int | None = None,
    facts: symbolic.Facts = symbolic.Facts.none(),
) -> bool:

    if dim is not None:
        # A version that only checks for contiguity in certain
        # dimension (e.g., to prioritize stride-1 range)
        if not isinstance(subset_a, subsets.Range) or not isinstance(subset_b, subsets.Range):
            raise NotImplementedError("Contiguous subset check only implemented for ranges")

        # Other dimensions must be equal
        for i, (s1, s2) in enumerate(zip(subset_a.ranges, subset_b.ranges)):
            if i == dim:
                continue
            if s1[0] != s2[0] or s1[1] != s2[1] or s1[2] != s2[2]:
                return False

        # Set of conditions for contiguous dimension
        ab = (subset_a[dim][1] + 1) == subset_b[dim][0]
        a_overlap_b = subset_a[dim][1] >= subset_b[dim][0]
        ba = (subset_b[dim][1] + 1) == subset_a[dim][0]
        b_overlap_a = subset_b[dim][1] >= subset_a[dim][0]
        # NOTE: Must check with "==" due to sympy using special types
        return ab == True or a_overlap_b == True or ba == True or b_overlap_a == True

    # General case
    bbunion = subsets.bounding_box_union(subset_a, subset_b, facts)
    try:
        if bbunion.num_elements() == (subset_a.num_elements() + subset_b.num_elements()):
            return True
    except TypeError:
        pass

    return False


def find_contiguous_subsets(
    subset_list: list[subsets.Subset], dim: int | None = None, facts: symbolic.Facts = symbolic.Facts.none()
) -> set[subsets.Subset]:
    """
    Finds the set of largest contiguous subsets in a list of subsets.

    :param subsets: Iterable of subset objects.
    :param dim: Check for contiguity only for the specified dimension.
    :return: A list of contiguous subsets.
    """
    # Currently O(n^3) worst case. TODO: improve
    subset_set = set(subset_list)
    while True:
        for sa, sb in itertools.product(subset_set, subset_set):
            if sa is sb:
                continue
            if sa.covers(sb, facts):
                subset_set.remove(sb)
                break
            elif sb.covers(sa, facts):
                subset_set.remove(sa)
                break
            elif are_subsets_contiguous(sa, sb, dim, facts=facts):
                subset_set.remove(sa)
                subset_set.remove(sb)
                subset_set.add(subsets.bounding_box_union(sa, sb, facts))
                break
        else:  # No modification performed
            break
    return subset_set


def constant_symbols(sdfg: SDFG) -> set[str]:
    """
    Returns a set of symbols that will never change values throughout the course
    of the given SDFG. Specifically, these are the input symbols (i.e., not
    defined in a particular scope) that are never set by interstate edges.

    :param sdfg: The input SDFG.
    :return: A set of symbol names that remain constant throughout the SDFG.
    """
    interstate_symbols = {k for e in sdfg.all_interstate_edges() for k in e.data.assignments.keys()}
    return set(sdfg.symbols) - interstate_symbols


def simplify_state(state: SDFGState, remove_views: bool = False) -> MultiDiGraph:
    """
    Returns a networkx MultiDiGraph object that contains all the access nodes
    and corresponding edges of an SDFG state. The removed code nodes and map
    scopes are replaced by edges that connect their ancestor and succesor access
    nodes.

    :param state: The input SDFG state.
    :return: The MultiDiGraph object.
    """

    sdfg = state.parent

    # Copy the whole state
    G = MultiDiGraph()
    for n in state.nodes():
        G.add_node(n)
    for n in state.nodes():
        for e in state.all_edges(n):
            G.add_edge(e.src, e.dst)
    # Collapse all mappings and their scopes into one node
    scope_children = state.scope_children()
    for n in scope_children[None]:
        if isinstance(n, nodes.EntryNode):
            G.add_edges_from([(n, x) for (y, x) in G.out_edges(state.exit_node(n))])
            G.remove_nodes_from(scope_children[n])
    # Remove all nodes that are not AccessNodes or have incoming
    # wcr edges and connect their predecessors and successors
    for n in state.nodes():
        if n in G.nodes():
            if not isinstance(n, nodes.AccessNode) or (remove_views and isinstance(sdfg.arrays[n.data], data.View)):
                for p in G.predecessors(n):
                    for c in G.successors(n):
                        G.add_edge(p, c)
                G.remove_node(n)
            else:
                for e in state.all_edges(n):
                    if e.data.wcr is not None:
                        for p in G.predecessors(n):
                            for s in G.successors(n):
                                G.add_edge(p, s)
                        G.remove_node(n)
                        break

    return G


def tile(sdfg: SDFG, map_entry: nodes.MapEntry, divides_evenly: bool, skew: bool, **tile_sizes: symbolic.SymbolicType):
    """
    Helper function that tiles a Map scope by the given sizes, in the
    given order.

    :param sdfg: The SDFG where the map resides.
    :param map_entry: The map entry node to tile.
    :param divides_evenly: If True, skips pre/postamble for cases
                           where the map dimension is not a multiplier
                           of the tile size.
    :param skew: If True, skews the tiled map to start from zero. Helps
                 compilers improve performance in certain cases.
    :param tile_sizes: An ordered dictionary of the map parameter names
                       to tile and their respective tile size (which can be
                       symbolic expressions).
    """
    # Avoid import loop
    from dace.transformation.dataflow import StripMining

    for k, v in tile_sizes.items():
        StripMining.apply_to(
            sdfg,
            dict(dim_idx=map_entry.params.index(k), tile_size=str(v), divides_evenly=divides_evenly, skew=skew),
            map_entry=map_entry,
        )


def permute_map(map_entry: nodes.MapEntry, perm: list[int]):
    """Permutes indices of a map according to a given list of integers."""
    map_entry.map.params = [map_entry.map.params[p] for p in perm]
    map_entry.map.range = [map_entry.map.range[p] for p in perm]


def extract_map_dims(
    sdfg: SDFG, map_entry: nodes.MapEntry, dims: list[int]
) -> tuple[nodes.MapEntry, nodes.MapEntry | None]:
    """
    Helper function that extracts specific map dimensions into an outer map.

    :param sdfg: The SDFG where the map resides.
    :param map_entry: Map entry node to extract.
    :param dims: A list of dimension indices to extract.
    :return: A 2-tuple containing the extracted map and the remainder map.
    :note: If all dimensions are extracted, the remainder map is None.
    """
    # Avoid import loop
    from dace.transformation.dataflow import MapCollapse, MapExpansion

    # Make extracted dimensions first
    permute_map(map_entry, dims + [i for i in range(len(map_entry.map.params)) if i not in dims])
    # Expand map
    if len(map_entry.map.params) > 1:
        entries = MapExpansion.apply_to(sdfg, map_entry=map_entry)

        # Collapse keeps the outer map's external memlets (already the union), so no repropagation.
        extracted_map = entries[0]
        for idx in range(len(dims) - 1):
            extracted_map, _ = MapCollapse.apply_to(
                sdfg,
                outer_map_entry=extracted_map,
                inner_map_entry=entries[idx + 1],
                permissive=True,  # Since MapExpansion creates sequential maps
                annotate=False,
            )

        # Collapse remaining maps, if any
        if len(dims) < len(entries):
            map_to_collapse = entries[len(dims)]
            for idx in range(len(dims), len(entries) - 1):
                map_to_collapse, _ = MapCollapse.apply_to(
                    sdfg,
                    outer_map_entry=map_to_collapse,
                    inner_map_entry=entries[idx + 1],
                    permissive=True,  # Since MapExpansion creates sequential maps
                    annotate=False,
                )
        else:
            # All dimensions extracted, no remainder
            map_to_collapse = None
    else:
        extracted_map = map_entry
        map_to_collapse = map_entry

    return extracted_map, map_to_collapse


def small_map_axes(state: SDFGState, map_entry: nodes.MapEntry, resolver: SymbolResolver) -> list[bool]:
    """Per map parameter, whether its extent is too small to share out."""
    # A range bound may be a SymExpr; its main expression is the extent
    extents = [symbolic.sympy.sympify(as_expr(end - begin + 1)) for begin, end, step in map_entry.map.range.ranges]
    # Only SMALL extents need map facts (one scope walk per map).
    small = state.sdfg.facts().small
    if not any(not extent.is_number and {str(free) for free in extent.free_symbols} <= small for extent in extents):
        axes = [bool(extent.is_number and extent < SMALL_CONSTANT_EXTENT) for extent in extents]
    else:
        facts = resolver.facts_at(state, map_entry)
        axes = [symbolic.is_small_extent(extent, facts) for extent in extents]
    indexed = small_dimension_params(state, map_entry, small)
    return [axis or param in indexed for axis, param in zip(axes, map_entry.map.params)]


def small_dimension_params(state: SDFGState, map_entry: nodes.MapEntry, small: AbstractSet[str]) -> dict[str, set[str]]:
    """Map params indexing small/literal-extent dimensions at fixed offset, with those size symbols; conservative."""
    params = set(map_entry.map.params)
    found: dict[str, set[str]] = {}
    for edge in [*state.out_edges(map_entry), *state.in_edges(state.exit_node(map_entry))]:
        memlet = edge.data
        if memlet.is_empty() or memlet.data not in state.sdfg.arrays:
            continue
        shape = state.sdfg.arrays[memlet.data].shape
        ranges = memlet.subset.ndrange()
        if len(ranges) != len(shape):
            continue
        for (begin, end, step), size in zip(ranges, shape):
            begin = symbolic.sympy.sympify(as_expr(begin))
            read = {str(free): free for free in begin.free_symbols}
            hits = params & set(read)
            if len(hits) != 1:
                continue
            (param,) = hits
            if read[param] in (begin - read[param]).free_symbols:
                continue
            size = symbolic.sympy.sympify(as_expr(size))
            if (size.is_number and size < SMALL_CONSTANT_EXTENT) or symbolic.is_small_sum(size, small):
                found.setdefault(param, set()).update(str(free) for free in size.free_symbols)
    return found


def collapsed_dimensions(map: nodes.Map) -> int:
    """How many dimensions OpenMP shares out together; 1 for a map that is no parallel loop."""
    return map.schedule.collapse if map.schedule == dtypes.ScheduleType.CPU_Multicore else 1


def fixed_thread_count(map: nodes.Map) -> int:
    """The number of OpenMP threads the map fixes; 0 for the default, or for a map that opens no team."""
    return map.schedule.num_threads if map.schedule in dtypes.CPU_SCHEDULES else 0


def fixed_block_size(map: nodes.Map) -> tuple[int, ...] | None:
    """The thread-block size the map fixes; ``None`` if it fixes none, or for a map that is no kernel (yet)."""
    return map.schedule.block_size if map.schedule in dtypes.GPU_KERNEL_SCHEDULES else None


def share_out_past_leading_small_axes(
    state: SDFGState, map_entry: nodes.MapEntry, resolver: SymbolResolver | None = None
) -> nodes.MapEntry | None:
    """Share leading SMALL axes and the first larger axis together, keeping order and one parallel region."""
    # Avoid import loop
    from dace.transformation.dataflow import MapCollapse

    resolver = resolver or SymbolResolver()
    small = small_map_axes(state, map_entry, resolver)
    if all(small):
        children = {edge.dst for edge in state.out_edges(map_entry)}
        if len(children) != 1:
            return None
        inner = next(iter(children))
        if not isinstance(inner, nodes.MapEntry) or all(small_map_axes(state, inner, resolver)):
            return None
        # Permissive: nested map takes outer schedule; inner range still cannot read outer params.
        if not MapCollapse.can_be_applied_to(
            state.sdfg, outer_map_entry=map_entry, inner_map_entry=inner, permissive=True
        ):
            inner.map.schedule = map_entry.map.schedule
            map_entry.map.schedule = dtypes.ScheduleType.Sequential
            return share_out_past_leading_small_axes(state, inner, resolver) or inner
        map_entry, _ = MapCollapse.apply_to(
            state.sdfg, outer_map_entry=map_entry, inner_map_entry=inner, permissive=True, save=False
        )
        small = small_map_axes(state, map_entry, resolver)
    first_large = small.index(False)
    if first_large == 0 or collapsed_dimensions(map_entry.map) > first_large:
        return None
    map_entry.map.schedule = map_entry.map.schedule.replace(collapse=first_large + 1)
    return map_entry


def scope_tree_recursive(state: SDFGState, entry: nodes.EntryNode | None = None) -> ScopeTree:
    """
    Returns a scope tree that includes scopes from nested SDFGs.

    :param state: The state that contains the root of the scope tree.
    :param entry: A scope entry node to set as root, otherwise the state is
                  the root if None is given.

    :note: This function adds a `state` attribute to the `ScopeTree` objects, it refers to
        the state to which the scope was found.
    """
    # We have to make a copy because we modify the `ScopeTree` objects that are returned and they
    #  are cached. We can not use `deepcopy()` here because this would also copy scope nodes,
    #  which we do not want. Thus we call `ScopeTree.copy()` which only copies the `ScopeTree`s
    #  inside `children` but everything else is just assigned.
    stree = copy.copy(state.scope_tree()[entry])
    stree.state = state  # Annotate state in tree

    # Add nested SDFGs as children
    def traverse(state: SDFGState, treenode: ScopeTree):
        snodes = copy.copy(state.scope_children()[treenode.entry])  # See above why.

        for node in snodes:
            if isinstance(node, nodes.NestedSDFG):
                for nstate in node.sdfg.states():
                    ntree = copy.copy(nstate.scope_tree()[None])  # See above why.
                    ntree.state = nstate
                    treenode.children.append(ntree)

        for child in treenode.children:
            # A scope of this state holds nested SDFGs too
            if not hasattr(child, "state"):
                child.state = state
            traverse(child.state, child)

    traverse(state, stree)
    return stree


def get_internal_scopes(
    state: SDFGState, entry: nodes.EntryNode, immediate: bool = False, recursive_scope_tree: ScopeTree | None = None
) -> list[tuple[SDFGState, nodes.EntryNode]]:
    """
    Returns all internal scopes within a given scope, including if they
    reside in nested SDFGs.

    :param state: State in which entry node resides.
    :param entry: The entry node to start from.
    :param immediate: If True, only returns the scopes that are immediately nested in the map.
    :param recursive_scope_tree: The recursive scope tree, see `scope_tree_recursive()` for more.
    """

    if recursive_scope_tree is None:
        recursive_scope_tree = scope_tree_recursive(state, entry)

    result = []

    def traverse(state: SDFGState, treenode: ScopeTree):
        for child in treenode.children:
            if child.entry is not None:
                result.append((state, child.entry))
                if not immediate:
                    traverse(state, child)
            else:  # Nested SDFG
                traverse(child.state, child)

    traverse(state, recursive_scope_tree)
    return result


def gpu_map_has_explicit_threadblocks(state: SDFGState, entry: nodes.EntryNode) -> bool:
    """
    Returns True if GPU_Device map has explicit thread-block maps nested within.
    """
    rstree = scope_tree_recursive(state, entry)
    internal_maps = get_internal_scopes(state, entry, recursive_scope_tree=rstree)
    if any(
        m.schedule == dtypes.ScheduleType.GPU_ThreadBlock  # Static or dynamic
        for _, m in internal_maps
    ):
        return True

    imm_maps = get_internal_scopes(state, entry, immediate=True, recursive_scope_tree=rstree)
    if any(m.schedule == dtypes.ScheduleType.Default for _, m in imm_maps):
        return True

    return False


def gpu_map_has_explicit_dyn_threadblocks(state: SDFGState, entry: nodes.EntryNode) -> bool:
    """
    Returns True if GPU_Device map has explicit thread-block maps nested within.
    """
    internal_maps = get_internal_scopes(state, entry)
    if any(dtypes.is_dynamic_thread_block(m.schedule) for _, m in internal_maps):
        return True

    return False


def reconnect_edge_through_map(
    state: SDFGState,
    edge: graph.MultiConnectorEdge[Memlet],
    new_node: nodes.EntryNode | nodes.ExitNode,
    keep_src: bool,
) -> tuple[graph.MultiConnectorEdge[Memlet], graph.MultiConnectorEdge[Memlet]]:
    """Reconnect an edge through map entry/exit, removing the old edge; returns both new edges."""
    if edge.data.is_empty():
        # Empty memlet binds scope without connectors; avoid leaving one side None.
        result = (
            state.add_edge(edge.src, edge.src_conn, new_node, None, Memlet()),
            state.add_edge(new_node, None, edge.dst, edge.dst_conn, Memlet()),
        )
        state.remove_edge(edge)
        return result
    if keep_src:
        result = state.add_edge_pair(
            new_node, edge.dst, edge.src, edge.data, internal_connector=edge.dst_conn, external_connector=edge.src_conn
        )
    else:
        result = state.add_edge_pair(
            new_node, edge.src, edge.dst, edge.data, internal_connector=edge.src_conn, external_connector=edge.dst_conn
        )
    state.remove_edge(edge)
    return result


def contained_in(state: SDFGState, node: nodes.Node, scope: nodes.EntryNode) -> bool:
    """
    Returns true if the specified node is contained within the scope opened
    by the given entry node (including through nested SDFGs).
    """
    # A node is contained within itself
    if node is scope:
        return True
    cursdfg = state.parent
    curstate = state
    curscope = state.entry_node(node)
    while cursdfg is not None:
        while curscope is not None:
            if curscope is scope:
                return True
            curscope = curstate.entry_node(curscope)
        curstate = cursdfg.parent
        curscope = cursdfg.parent_nsdfg_node
        cursdfg = cursdfg.parent_sdfg
    return False


def get_parent_map(state: SDFGState, node: nodes.Node | None = None) -> tuple[nodes.EntryNode, SDFGState] | None:
    """
    Returns the map in which the state (and node) are contained in, or None if
    it is free.

    :param state: The state to test or parent of the node to test.
    :param node: The node to test (optional).
    :return: A tuple of (entry node, state) or None.
    """
    cursdfg = state.parent
    curstate = state
    curscope = node
    while cursdfg is not None:
        if curscope is not None:
            curscope = curstate.entry_node(curscope)
            if curscope is not None:
                return curscope, curstate
        curstate = cursdfg.parent
        curscope = cursdfg.parent_nsdfg_node
        cursdfg = cursdfg.parent_sdfg
    return None


def redirect_edge(
    state: SDFGState,
    edge: graph.MultiConnectorEdge[Memlet],
    new_src: nodes.Node | None = None,
    new_dst: nodes.Node | None = None,
    new_src_conn: str | None = None,
    new_dst_conn: str | None = None,
    new_data: str | None = None,
    new_memlet: Memlet | None = None,
) -> graph.MultiConnectorEdge[Memlet]:
    """
    Redirects an edge in a state. Choose which elements to override by setting
    the keyword arguments.

    :param state: The SDFG state in which the edge resides.
    :param edge: The edge to redirect.
    :param new_src: If provided, redirects the source of the new edge.
    :param new_dst: If provided, redirects the destination of the new edge.
    :param new_src_conn: If provided, renames the source connector of the edge.
    :param new_dst_conn: If provided, renames the destination connector of the
                         edge.
    :param new_data: If provided, changes the data on the memlet of the edge,
                     and the entire associated memlet tree.
    :param new_memlet: If provided, changes only the memlet of the new edge.
    :return: The new, redirected edge.
    :note: ``new_data`` and ``new_memlet`` cannot be used at the same time.
    """
    if new_data is not None and new_memlet is not None:
        raise ValueError("new_data and new_memlet cannot both be given.")
    mtree = None
    if new_data is not None:
        mtree = state.memlet_tree(edge)
    state.remove_edge(edge)
    if new_data is not None:
        memlet = copy.deepcopy(edge.data)
        memlet.data = new_data
        # Rename on full memlet tree
        for e in mtree:
            e.data.data = new_data
    else:
        memlet = new_memlet or edge.data
    new_edge = state.add_edge(
        new_src or edge.src, new_src_conn or edge.src_conn, new_dst or edge.dst, new_dst_conn or edge.dst_conn, memlet
    )
    return new_edge


def make_map_internal_write_external(
    sdfg: SDFG, state: SDFGState, map_exit: nodes.MapExit, access: nodes.AccessNode, sink: nodes.AccessNode
):
    """
    Any writes to the Access node `access` that occur inside the Map with exit node `map_exit` are redirected to the
    Access node `sink` that is outside the Map. This method will remove, if possible, `access` and replace it with a
    transient.

    :param sdfg: The SDFG in which the Access node resides.
    :param state: The State in which the Access node resides.
    :param map_exit: The exit node of the Map.
    :param access: The Access node being written inside the Map.
    :param sink: The Access node to be written outside the Map.
    """

    # Special case for scalars: if there is no write conflict resolution, then abort, since it is implied that the
    # scalar is thread-local.
    if isinstance(access.desc(sdfg), data.Scalar):
        if any(e.data.wcr is None for e in state.in_edges(access)):
            return
    # Ignore views
    if isinstance(access.desc(sdfg), data.View):
        return

    # Compute the union of the destination subsets of the edges that write to `access.`
    facts = state.facts_at(access)
    in_union = None
    map_dependency = False
    for e in state.in_edges(access):
        subset = e.data.get_dst_subset(e, state)
        if any(str(s) in map_exit.map.params for s in subset.free_symbols):
            map_dependency = True
        if in_union is None:
            in_union = subset
        else:
            in_union = subsets.union(in_union, subset, facts)

    # If none of the input subsets depend on the map parameters, then abort, since the array is thread-local.
    if not map_dependency:
        return

    # Check if the union covers the output edges of `access.`
    covers_out = True
    if in_union is None:
        covers_out = False
    else:
        for e in state.out_edges(access):
            subset = e.data.get_src_subset(e, state)
            if not in_union.covers(subset, facts):
                covers_out = False
                break

    # If the union covers the output edges of `access`, then we can remove `access` and replace it with a transient.
    if covers_out:
        shape = in_union.size()
        if shape == [1]:
            name, _ = sdfg.add_scalar(access.data, access.desc(sdfg).dtype, transient=True, find_new_name=True)
        else:
            name, _ = sdfg.add_array(access.data, shape, access.desc(sdfg).dtype, transient=True, find_new_name=True)
        new_n = state.add_access(name)
        visited = set()
        for e in state.in_edges(access):
            if e in visited:
                continue
            offset = e.data.get_dst_subset(e, state)
            # NOTE: There can be nested Maps. Therefore, we need to iterate over the MemletTree.
            for e2 in state.memlet_tree(e):
                if e2 in visited:
                    continue
                visited.add(e2)
                src_subset = e2.data.get_src_subset(e2, state)
                dst_subset = e2.data.get_dst_subset(e2, state)
                dst = new_n if e2.dst is access else e2.dst
                state.add_edge(
                    e2.src,
                    e2.src_conn,
                    dst,
                    e2.dst_conn,
                    Memlet(data=name, subset=dst_subset.offset_new(offset, negative=True), other_subset=src_subset),
                )
            src_subset = e.data.get_src_subset(e, state)
            dst_subset = e.data.get_dst_subset(e, state)
            state.add_memlet_path(
                new_n,
                map_exit,
                sink,
                memlet=Memlet(
                    data=sink.data,
                    subset=copy.deepcopy(dst_subset),
                    other_subset=dst_subset.offset_new(dst_subset, negative=True),
                ),
            )
        for e in state.out_edges(access):
            if e in visited:
                continue
            offset = e.data.get_src_subset(e, state)
            # NOTE: There can be nested Maps. Therefore, we need to iterate over the MemletTree.
            for e2 in state.memlet_tree(e):
                if e2 in visited:
                    continue
                visited.add(e2)
                src_subset = e2.data.get_src_subset(e2, state)
                dst_subset = e2.data.get_dst_subset(e2, state)
                src = new_n if e2.src is access else e2.src
                state.add_edge(
                    src,
                    e2.src_conn,
                    e2.dst,
                    e2.dst_conn,
                    Memlet(data=name, subset=src_subset.offset_new(offset, negative=True), other_subset=dst_subset),
                )
        for e in visited:
            state.remove_edge(e)
        state.remove_node(access)
    # Otherwise, we only add a memlet path to the sink.
    else:
        for e in state.in_edges(access):
            subset = e.data.get_dst_subset(e, state)
            state.add_memlet_path(
                access,
                map_exit,
                sink,
                memlet=Memlet(data=sink.data, subset=copy.deepcopy(subset), other_subset=copy.deepcopy(subset)),
            )


def all_isedges_between(src: ControlFlowBlock, dst: ControlFlowBlock) -> Iterable[Edge[InterstateEdge]]:
    """
    Collects all interstate edges that may lie on a path between two blocks (e.g., states, loop regions).

    The result is conservative: when paths cross nested control-flow regions,
    interstate edges inside those regions that may contribute to the path are
    included as well.

    :param src: The control-flow block where the path starts.
    :param dst: The control-flow block where the path ends.
    :return: An iterable of unique interstate edges that may be encountered on
             any path from ``src`` to ``dst``.
    """

    def _parent_chain(block: ControlFlowBlock) -> list[ControlFlowRegion]:
        result = [block.parent_graph]
        while not isinstance(result[-1], SDFG):
            result.append(result[-1].parent_graph)
        return result

    def _edge_key(edge: Edge[InterstateEdge]) -> tuple[int, int, str | None, tuple[tuple[str, str], ...]]:
        condition = edge.data.condition.as_string if edge.data.condition else None
        assignments = tuple(sorted((str(k), str(v)) for k, v in edge.data.assignments.items()))
        return (id(edge.src), id(edge.dst), condition, assignments)

    def _add_edge(
        edges: dict[tuple[int, int, str | None, tuple[tuple[str, str], ...]], Edge[InterstateEdge]],
        edge: Edge[InterstateEdge],
    ) -> None:
        edges[_edge_key(edge)] = edge

    if src.sdfg is not dst.sdfg:
        raise RuntimeError("Blocks reside in different SDFGs")

    if src.parent_graph is dst.parent_graph:
        # Simple case where both blocks reside in the same graph:
        edges: dict[tuple[int, int, str | None, tuple[tuple[str, str], ...]], Edge[InterstateEdge]] = {}
        for p in src.parent_graph.all_simple_paths(src, dst, as_edges=True):
            for e in p:
                _add_edge(edges, e)
                if isinstance(e.dst, ControlFlowRegion):
                    for nested_edge in e.dst.all_interstate_edges():
                        _add_edge(edges, nested_edge)
        return list(edges.values())
    else:
        # In the case where the two blocks are not in the same graph, we follow this procedure:
        # 1. Collect the list of control flow regions on the direct path between the source and destination:
        #   a) Determine the 'lowest common parent' region
        #   b) Determine the list of parents of the source before the common parent is reached
        #   c) Determine the list of parents of the destination before the common parent is reached.
        # 2. In each of the parents of the source, add all edges from the source or the next parent until the
        #    end(s) of each region to the result
        # 3. In each of the destination's parents, add all edges from the start block on until the destination
        #    or next parent to the result.
        # 4. In the lowest common parent region, find all edge paths between the next parent regions for both
        #    the source and destination.
        # Note that for each edge, if the destination is a control flow region, any edges inside of it may also
        # be on the path and consequently also need to be added.
        edges: dict[tuple[int, int, str | None, tuple[tuple[str, str], ...]], Edge[InterstateEdge]] = {}

        # Step 1.a): Find the lowest common parent region.
        all_parent_regions_src = _parent_chain(src)
        all_parent_regions_dst = _parent_chain(dst)
        common_parent = next((region for region in all_parent_regions_src if region in all_parent_regions_dst), None)
        if common_parent is None:
            raise RuntimeError("No common parent found")

        # Step 1.b) and 1.c): Determine the list of parents involved in the path for the source and destination.
        involved_src: list[ControlFlowRegion] = []
        involved_dst: list[ControlFlowRegion] = []
        for r in all_parent_regions_src:
            if r is common_parent:
                break
            involved_src.append(r)
        for r in all_parent_regions_dst:
            if r is common_parent:
                break
            involved_dst.append(r)

        # Step 2
        src_pivot = src
        for r in involved_src:
            if isinstance(r, ConditionalBlock):
                src_pivot = r
                continue
            for sink in r.sink_nodes():
                for p in r.all_simple_paths(src_pivot, sink, as_edges=True):
                    for e in p:
                        _add_edge(edges, e)
                        if isinstance(e.dst, ControlFlowRegion):
                            for nested_edge in e.dst.all_interstate_edges():
                                _add_edge(edges, nested_edge)
            src_pivot = r
        # Step 3
        dst_pivot = dst
        for r in involved_dst:
            if isinstance(r, ConditionalBlock):
                dst_pivot = r
                continue
            for p in r.all_simple_paths(r.start_block, dst_pivot, as_edges=True):
                for e in p:
                    _add_edge(edges, e)
                    if isinstance(e.dst, ControlFlowRegion):
                        for nested_edge in e.dst.all_interstate_edges():
                            _add_edge(edges, nested_edge)
            dst_pivot = r

        # Step 4
        paths = common_parent.all_simple_paths(src_pivot, dst_pivot, as_edges=True)
        for p in paths:
            for e in p:
                _add_edge(edges, e)
                if isinstance(e.src, ControlFlowRegion) and e.src is not src_pivot:
                    for nested_edge in e.src.all_interstate_edges():
                        _add_edge(edges, nested_edge)
                if isinstance(e.dst, ControlFlowRegion) and e.dst is not dst_pivot:
                    for nested_edge in e.dst.all_interstate_edges():
                        _add_edge(edges, nested_edge)

        return list(edges.values())


def _assigned_names_in_ast(node: ast.AST) -> set[str]:
    """
    Returns symbol names assigned by an assignment-target AST node (left-hand side of an assignment).

    :param node: The AST node representing an assignment target.
    :return: A set of assigned symbol names extracted from the target.
    """
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, (ast.Tuple, ast.List)):
        result = set()
        for elt in node.elts:
            result.update(_assigned_names_in_ast(elt))
        return result
    return set()


def _symbols_assigned_in_codeblock(codeblock: CodeBlock | None) -> set[str]:
    """
    Collects symbols assigned within a Python code block.

    Only assignment-like statements represented as Python AST nodes are
    inspected.

    :param codeblock: The code block to inspect.
    :return: A set of symbol names assigned within the code block.
    """
    if codeblock is None or not isinstance(codeblock.code, list):
        return set()

    result = set()
    for stmt in codeblock.code:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                result.update(_assigned_names_in_ast(target))
        elif isinstance(stmt, ast.AnnAssign):
            result.update(_assigned_names_in_ast(stmt.target))
        elif isinstance(stmt, ast.AugAssign):
            result.update(_assigned_names_in_ast(stmt.target))
    return result


def _modified_symbols_in_region(region: ControlFlowRegion) -> set[str]:
    """
    Collects symbols modified directly by control flow region metadata.

    This currently includes loop variables and symbols assigned in loop
    initializer and update code blocks.

    :param region: The control-flow region to inspect.
    :return: A set of symbol names modified by the region metadata itself.
    """
    result = set()
    if isinstance(region, LoopRegion):
        if region.loop_variable:
            result.add(region.loop_variable)
        result.update(_symbols_assigned_in_codeblock(region.init_statement))
        result.update(_symbols_assigned_in_codeblock(region.update_statement))
    return result


def modified_symbols_between(src: ControlFlowBlock, dst: ControlFlowBlock) -> set[str]:
    """
    Returns symbols that may be modified on any path between two blocks.

    In addition to assignments on interstate edges, this includes symbol
    mutations expressed in loop-region metadata, such as loop initializers,
    update statements, and loop variables.

    :param src: The control-flow block where the path starts.
    :param dst: The control-flow block where the path ends.
    :return: A conservative set of symbol names that may be modified on any
             path between ``src`` and ``dst``.
    """
    result = set()
    for edge in all_isedges_between(src, dst):
        result.update(edge.data.assignments.keys())
        if isinstance(edge.src, ControlFlowRegion):
            result.update(_modified_symbols_in_region(edge.src))
        if isinstance(edge.dst, ControlFlowRegion):
            result.update(_modified_symbols_in_region(edge.dst))
    return result


def replace_sdfg_dtypes(
    sdfg: SDFG,
    from_type: typeclass,
    to_type: typeclass,
) -> int:
    """
    Iterate over an SDFG and replace all instances of simple data types
    like float64 with another data type.

    Returns:
        int: Number of replacements performed.
    """
    swaps_count = 0

    if sdfg.orig_sdfg:
        for nested_sdfg in sdfg.orig_sdfg.all_sdfgs_recursive():
            swaps_count = _change_sdfg_type(nested_sdfg, from_type, to_type, swaps_count)

    for nested_sdfg in sdfg.all_sdfgs_recursive():
        swaps_count = _change_sdfg_type(nested_sdfg, from_type, to_type, swaps_count)

    return swaps_count


def _change_sdfg_type(sdfg: SDFG, from_type: typeclass, to_type: typeclass, swaps_count: int) -> int:
    # Swap nodes
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.Node):
            for in_con_name, in_con_type in node.in_connectors.items():
                if in_con_type == from_type:
                    node.in_connectors[in_con_name] = to_type
                    swaps_count += 1
                elif _is_pointer(in_con_type):
                    if in_con_type.base_type == from_type:
                        node.in_connectors[in_con_name] = dtypes.pointer(to_type)
                        swaps_count += 1

            for out_con_name, out_con_type in node.out_connectors.items():
                if out_con_type == from_type:
                    node.out_connectors[out_con_name] = to_type
                    swaps_count += 1
                elif _is_pointer(out_con_type):
                    if out_con_type.base_type == from_type:
                        node.out_connectors[out_con_name] = dtypes.pointer(to_type)
                        swaps_count += 1

    # Swap symbols
    for sym_name, sym_type in sdfg.symbols.items():
        if sym_type == from_type:
            sdfg.set_symbol_type(sym_name, to_type)
            swaps_count += 1

    # Swap array types
    for array_desc in sdfg.arrays.values():
        if array_desc.dtype == from_type:
            array_desc.dtype = to_type
            swaps_count += 1

    # Swap structures and structure views
    for array_desc in sdfg._arrays.values():
        if _is_structure(array_desc) or _is_structure_view(array_desc):
            swaps_count = _change_structure_type(array_desc, from_type, to_type, swaps_count)

    # Change dace.data.struct field types
    for array_desc in sdfg._arrays.values():
        if _is_structure(array_desc):
            if _is_pointer(array_desc.dtype):
                if isinstance(array_desc.dtype.base_type, dtypes.struct):
                    for field_name, field_desc in array_desc.dtype.base_type.fields.items():
                        if field_desc == dtypes.pointer(from_type):
                            array_desc.dtype.base_type.fields[field_name] = dtypes.pointer(to_type)
                            swaps_count += 1

    return swaps_count


def _change_structure_type(descriptor: data.Array, from_type: typeclass, to_type: typeclass, swaps_count: int) -> int:
    """Change structure type for Structure or StructureView descriptors."""
    # Swap the Structure dtype definition
    if _is_pointer(descriptor.dtype):
        if isinstance(descriptor.dtype.base_type, dtypes.struct):
            swaps_count = _change_struct_type(descriptor.dtype.base_type, from_type, to_type, swaps_count)

    swaps_count = _change_member_types(descriptor, from_type, to_type, swaps_count)
    return swaps_count


def _change_struct_type(descriptor: dtypes.struct, from_type: typeclass, to_type: typeclass, swaps_count: int) -> int:
    """Recursively change field types in a struct descriptor."""
    for field_name, field_desc in descriptor.fields.items():
        if _is_pointer(field_desc):
            base_type = field_desc.base_type
            if isinstance(base_type, dtypes.struct):
                swaps_count = _change_struct_type(base_type, from_type, to_type, swaps_count)
            elif base_type == from_type:
                descriptor.fields[field_name] = dtypes.pointer(to_type)
                swaps_count += 1
        elif field_desc == from_type:
            descriptor.fields[field_name] = to_type
            swaps_count += 1
    return swaps_count


def _change_member_types(descriptor: data.Array, from_type: typeclass, to_type: typeclass, swaps_count: int) -> int:
    """Change member types for descriptors with members attribute."""
    if not isinstance(descriptor, data.Structure):
        raise TypeError(f"Expected type with member attr but got {descriptor}")

    for member_descriptor in descriptor.members.values():
        if _is_structure(member_descriptor):
            swaps_count = _change_structure_type(member_descriptor, from_type, to_type, swaps_count)
        elif member_descriptor.dtype == from_type:
            member_descriptor.dtype = to_type
            swaps_count += 1
    return swaps_count


def _is_structure(obj) -> bool:
    """Check if object is a Structure."""
    return isinstance(obj, data.Structure)


def _is_pointer(obj) -> bool:
    """Check if object is a pointer type."""
    return isinstance(obj, dtypes.pointer)


def _is_structure_view(obj) -> bool:
    """Check if object is a StructureView."""
    return isinstance(obj, data.StructureView)


def move_branch_cfg_up_discard_conditions(if_block: ConditionalBlock, body_to_take: ControlFlowRegion):
    """
    Move a branch of a ``ConditionalBlock`` up into its parent CFG, replacing the
    conditional with the selected branch body and discarding the condition check
    and every other branch. Incoming and outgoing edges of the conditional are
    rewired to the spliced branch's start and end nodes.

    :param if_block: The conditional block to dissolve.
    :param body_to_take: The branch body whose nodes and edges are spliced into
        ``if_block.parent_graph`` in place of ``if_block``.
    """
    bodies = {b for _, b in if_block.branches}
    assert body_to_take in bodies
    assert isinstance(if_block, ConditionalBlock)

    graph = if_block.parent_graph

    node_map = dict()
    new_start_block = None
    new_end_block = None

    # Read both entries before mutating: ``add_node`` can change ``graph.start_block``.
    body_start_block = body_to_take.start_block
    if_block_is_start = graph.start_block == if_block

    for node in body_to_take.nodes():
        copynode = copy.deepcopy(node)
        node_map[node] = copynode
        start_block_case = (body_start_block == node) and if_block_is_start
        if body_start_block == node:
            assert new_start_block is None
            new_start_block = copynode
        if body_to_take.out_degree(node) == 0:
            assert new_end_block is None
            new_end_block = copynode
        # Ensure copied branch has a unique label; duplicate block names are invalid.
        graph.add_node(copynode, is_start_block=start_block_case, ensure_unique_name=True)

    for edge in body_to_take.edges():
        src = node_map[edge.src]
        dst = node_map[edge.dst]
        graph.add_edge(src, dst, copy.deepcopy(edge.data))

    for ie in graph.in_edges(if_block):
        graph.add_edge(ie.src, new_start_block, copy.deepcopy(ie.data))
    for oe in graph.out_edges(if_block):
        graph.add_edge(new_end_block, oe.dst, copy.deepcopy(oe.data))

    graph.remove_node(if_block)


def get_parent_map_and_loop_scopes(
    root_sdfg: SDFG,
    node: nodes.MapEntry | ControlFlowRegion | nodes.Tasklet | ConditionalBlock,
    parent_state: SDFGState | None,
):
    """Enclosing MapEntry/LoopRegion scopes of ``node``, innermost first across CFG and nested boundaries."""
    scope_dict = parent_state.scope_dict() if parent_state is not None else None
    cur_node = node
    parent_scopes = list()

    if isinstance(cur_node, (nodes.MapEntry, nodes.Tasklet, nodes.LibraryNode)):
        # LibraryNode is a scope child like Tasklet; include its parent MapEntry scopes for callers.
        while scope_dict[cur_node] is not None:
            if isinstance(scope_dict[cur_node], nodes.MapEntry):
                parent_scopes.append(scope_dict[cur_node])
            cur_node = scope_dict[cur_node]

    parent_graph = parent_state.parent_graph if parent_state is not None else node.parent_graph
    parent_sdfg = parent_state.sdfg if parent_state is not None else node.parent_graph.sdfg
    while parent_graph != parent_sdfg:
        if isinstance(parent_graph, LoopRegion):
            parent_scopes.append(parent_graph)
        parent_graph = parent_graph.parent_graph

    parent_nsdfg_node = parent_sdfg.parent_nsdfg_node
    parent_nsdfg_parent_state = parent_sdfg.parent if parent_nsdfg_node is not None else None
    while parent_nsdfg_node is not None and parent_nsdfg_parent_state is not None:
        scope_dict = parent_nsdfg_parent_state.scope_dict()
        cur_node = parent_nsdfg_node
        while scope_dict[cur_node] is not None:
            if isinstance(scope_dict[cur_node], nodes.MapEntry):
                parent_scopes.append(scope_dict[cur_node])
            cur_node = scope_dict[cur_node]

        parent_graph = parent_nsdfg_parent_state.parent_graph
        parent_sdfg = parent_graph.sdfg
        while parent_graph != parent_sdfg:
            if isinstance(parent_graph, LoopRegion):
                parent_scopes.append(parent_graph)
            parent_graph = parent_graph.parent_graph

        parent_nsdfg_node = parent_sdfg.parent_nsdfg_node
        parent_nsdfg_parent_state = parent_sdfg.parent if parent_nsdfg_node is not None else None

    return parent_scopes
