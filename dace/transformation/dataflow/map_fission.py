# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Map Fission transformation."""

import ast
from collections import Counter, defaultdict
from copy import deepcopy as dcpy
from functools import reduce

from ordered_set import OrderedSet

from dace import data as dt
from dace import dtypes, subsets, symbolic
from dace import memlet as mm
from dace import sdfg as sd
from dace.libraries.standard.nodes.reduce import Reduce
from dace.properties import CodeBlock
from dace.sdfg import graph as gr
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.propagation import propagate_memlets_sdfg, propagate_memlets_state, propagate_subset
from dace.sdfg.state import ConditionalBlock, LoopRegion, SymbolResolver
from dace.symbolic import py_floor, pystr_to_symbolic
from dace.transformation import helpers, transformation


@transformation.explicit_cf_compatible
class MapFission(transformation.SingleStateTransformation):
    """Implements the MapFission transformation.
    Map fission refers to subsuming a map scope into its internal subgraph,
    essentially replicating the map into maps in all of its internal
    components. This also extends the dimensions of "border" transient
    arrays (i.e., those between the maps), in order to retain program
    semantics after fission.

    There are two cases that match map fission:

        1. A map with an arbitrary subgraph with more than one computational
           (i.e., non-access) node. The use of arrays connecting the
           computational nodes must be limited to the subgraph, and non
           transient arrays may not be used as "border" arrays.
        2. A map with one internal node that is a nested SDFG, in which
           each state matches the conditions of case (1).

    If a map has nested SDFGs in its subgraph, they are not considered in
    the case (1) above, and MapFission must be invoked again on the maps
    with the nested SDFGs in question.
    """

    map_entry = transformation.PatternNode(nodes.EntryNode)
    nested_sdfg = transformation.PatternNode(nodes.NestedSDFG)

    @staticmethod
    def annotates_memlets():
        return False

    @classmethod
    def expressions(cls):
        return [
            sdutil.node_path_graph(cls.map_entry),
            sdutil.node_path_graph(cls.map_entry, cls.nested_sdfg),
        ]

    @staticmethod
    def _components(subgraph: gr.SubgraphView) -> list[tuple[nodes.Node, nodes.Node]]:
        """
        Returns the list of tuples non-array components in this subgraph.
        Each element in the list is a 2 tuple of (input node, output node) of
        the component.
        """
        graph = subgraph if isinstance(subgraph, sd.SDFGState) else subgraph.graph
        schildren = subgraph.scope_children()
        ns = [
            (n, graph.exit_node(n)) if isinstance(n, nodes.EntryNode) else (n, n)
            for n in schildren[None]
            if isinstance(n, (nodes.CodeNode, nodes.EntryNode))
        ]

        return ns

    @staticmethod
    def reduction_nodes(
        graph: sd.SDFGState, nsdfg_node: nodes.NestedSDFG, map_exit: nodes.MapExit
    ) -> list[nodes.AccessNode]:
        """The per-iteration access nodes a nested-SDFG body writes and only the map exit reads, such as the
        ``nested SDFG -> access node -wcr-> map exit`` a reduction leaves the body through."""
        sdfg = graph.sdfg
        found = []
        for e in graph.out_edges(nsdfg_node):
            node = e.dst
            if not isinstance(node, nodes.AccessNode) or not sdfg.arrays[node.data].transient:
                continue
            outs = graph.out_edges(node)
            if graph.in_degree(node) != 1 or not outs or any(o.dst is not map_exit for o in outs):
                continue
            # The fold names the container past the exit, so a memlet in terms of ``node`` must say where it writes
            if any(
                pe.data.data == node.data and pe.data.other_subset is None for o in outs for pe in graph.memlet_path(o)
            ):
                continue
            found.append(node)
        if not found:
            return found
        uses = Counter(n.data for state in sdfg.states() for n in state.data_nodes())
        return [node for node in found if uses[node.data] == 1]

    @staticmethod
    def fold_reduction_nodes(graph: sd.SDFGState, nsdfg_node: nodes.NestedSDFG, map_exit: nodes.MapExit) -> None:
        """Write the map exit directly from the nested SDFG, with the memlet (and write-conflict resolution) the
        access node passed on, and drop the access node."""
        for node in MapFission.reduction_nodes(graph, nsdfg_node, map_exit):
            (feed,) = graph.in_edges(node)
            for e in graph.out_edges(node):
                path = graph.memlet_path(e)
                outer = path[-1].dst.data
                for pe in path:
                    if pe.data.data == node.data:
                        pe.data = mm.Memlet(
                            data=outer,
                            subset=pe.data.other_subset,
                            volume=pe.data.volume,
                            dynamic=pe.data.dynamic,
                            wcr=pe.data.wcr,
                            wcr_nonatomic=pe.data.wcr_nonatomic,
                        )
                graph.add_edge(nsdfg_node, feed.src_conn, map_exit, e.dst_conn, dcpy(e.data))
            graph.remove_node(node)
            graph.sdfg.remove_data(node.data, validate=False)

    @staticmethod
    def written_once_unread(sdfg: sd.SDFG, names: OrderedSet[str]) -> bool:
        """Whether each container in ``names`` is written by one edge of ``sdfg`` and read nowhere in it: fission puts
        the reduction the removed map performed on every write."""
        writes = dict.fromkeys(names, 0)
        for state in sdfg.states():
            for node in state.data_nodes():
                if node.data in writes:
                    if state.out_degree(node) > 0:
                        return False
                    writes[node.data] += state.in_degree(node)
        if any(count != 1 for count in writes.values()):
            return False
        for region in sdfg.all_control_flow_regions():
            if any(names & e.data.read_symbols() for e in region.edges()):
                return False
            if isinstance(region, LoopRegion) and any(
                code is not None and names & code.get_free_symbols()
                for code in (region.init_statement, region.loop_condition, region.update_statement)
            ):
                return False
        return True

    @staticmethod
    def _border_arrays(sdfg: sd.SDFG, parent, subgraph):
        """Returns a set of array names that are local to the fission
        subgraph."""
        nested = isinstance(parent, sd.SDFGState)
        schildren = subgraph.scope_children()
        subset = gr.SubgraphView(parent, schildren[None])
        if nested:
            # Views alias storage that already spans every iteration
            return {
                node.data
                for node in subset.nodes()
                if isinstance(node, nodes.AccessNode)
                and sdfg.arrays[node.data].transient
                and not isinstance(sdfg.arrays[node.data], dt.View)
            }
        else:
            return {node.data for node in subset.nodes() if isinstance(node, nodes.AccessNode)}

    @staticmethod
    def storage_outside(split: nodes.Map, storage: dtypes.StorageType) -> dtypes.StorageType:
        """Where a transient of ``storage`` in the body of ``split`` lives once fission hands it from map to map: a
        register or shared memory exists only within one iteration or block, so kernels hand it over in device memory,
        and for other maps the storage is inferred again."""
        if storage not in (dtypes.StorageType.Register, dtypes.StorageType.GPU_Shared):
            return storage
        on_device = split.schedule in dtypes.GPU_KERNEL_SCHEDULES
        return dtypes.StorageType.GPU_Global if on_device else dtypes.StorageType.Default

    @staticmethod
    def iteration_invariant_copies(state: sd.SDFGState, map_entry: nodes.MapEntry, subgraph, border_arrays) -> set[str]:
        """Border transients written only by copies from ``map_entry`` that read no map parameter.

        Every iteration copies the same value into them, so fission keeps them unwidened: the copy moves in
        front of the new maps once, and every new map reads the one value.
        """
        params = set(map_entry.map.params)
        candidates: dict[str, bool] = {}
        for node in subgraph.nodes():
            if not isinstance(node, nodes.AccessNode) or node.data not in border_arrays:
                continue
            in_edges = state.in_edges(node)
            invariant = bool(in_edges)
            for e in in_edges:
                if e.src is not map_entry or e.data.is_empty():
                    invariant = False
                    break
                src_subset = e.data.get_src_subset(e, state)
                if src_subset is None or params & {str(s) for s in src_subset.free_symbols}:
                    invariant = False
                    break
            candidates[node.data] = candidates.get(node.data, True) and invariant
        return {name for name, invariant in candidates.items() if invariant}

    @staticmethod
    def iteration_disjoint_arrays(state: sd.SDFGState, map_entry: nodes.MapEntry, subgraph, border_arrays) -> set[str]:
        """Border transients that every access in ``subgraph`` indexes at ``p + c`` in some dimension for each map
        parameter ``p``: the iterations already keep their elements apart, so fission keeps them unwidened (ICON VT's
        ``cfl_clipping[jc, jk]`` between the ``jc`` maps of the level kernel, also read after it).
        """
        params = list(map_entry.map.params)
        candidates: dict[str, bool] = {}
        for node in subgraph.nodes():
            if not isinstance(node, nodes.AccessNode) or node.data not in border_arrays:
                continue
            disjoint = candidates.get(node.data, True)
            for e in state.all_edges(node):
                if not disjoint:
                    break
                if e.data.is_empty():
                    continue
                subset = e.data.subset if e.data.data == node.data else e.data.other_subset
                disjoint = subset is not None and all(MapFission.fixed_at_parameter(subset, param) for param in params)
            candidates[node.data] = disjoint
        return {name for name, disjoint in candidates.items() if disjoint}

    @staticmethod
    def fixed_at_parameter(subset: subsets.Subset, param: str) -> bool:
        """Whether ``subset`` holds one dimension at a single index ``param + c``."""
        for begin, end, step in subset.ndrange():
            begin = pystr_to_symbolic(str(begin))
            if begin != pystr_to_symbolic(str(end)):
                continue
            found = {str(free): free for free in begin.free_symbols}.get(param)
            if found is not None and found not in (begin - found).free_symbols:
                return True
        return False

    @staticmethod
    def map_dimensions_lead(subset: subsets.Range, params: list[str]) -> bool:
        """Whether a copy whose other end is a widened border transient still pairs its dimensions in order.

        Fission prepends the map dimensions to the transient, so the other container's subset must index the map
        parameters, one per dimension and in map order, before any other dimension longer than one element.
        """
        tags: list[str] = []
        for dim, size in zip(subset.ranges, subset.size()):
            used = [p for p in params if p in symbolic.symlist(list(dim))]
            if len(used) > 1:
                return False
            if used:
                tags.append(used[0])
            elif size != 1:
                tags.append("")
        return tags[: len(params)] == params and all(tag == "" for tag in tags[len(params) :])

    @staticmethod
    def misordered_copies(
        state, edges, borders, params: list[str], boundary=(), placed=None
    ) -> list[gr.MultiConnectorEdge]:
        """The copies between a border transient and another container that would pair dimensions out of order once
        the transient is widened. ``edges`` are the candidate edges, ``boundary`` the fissioned map's own entry and
        exit (which lead to containers outside it), and ``placed(container, subset)`` gives the subset fission leaves a
        container with (a nested-SDFG connector takes its outer memlet's dimensions)."""
        found = []
        for e in edges:
            if e.data.is_empty() or not all(isinstance(n, nodes.AccessNode) or n in boundary for n in (e.src, e.dst)):
                continue
            ends = [(e.src, e.data.get_src_subset), (e.dst, e.data.get_dst_subset)]
            border = [n for n, _ in ends if isinstance(n, nodes.AccessNode) and n.data in borders]
            if len(border) != 1:
                continue
            ((other, subset_of),) = [(n, get) for n, get in ends if n is not border[0]]
            subset = subset_of(e, state)
            if subset is not None and placed is not None:
                subset = placed(other.data, subset)
            if subset is None or not MapFission.map_dimensions_lead(subset, params):
                found.append(e)
        return found

    @staticmethod
    def _copy_indices(state, edge) -> tuple[list, list, list] | None:
        """The ranges of an elementwise copy map for ``edge`` and the element each side reads or writes, or ``None``
        if the two subsets do not pair their non-unit dimensions in order."""
        src, dst = edge.data.get_src_subset(edge, state), edge.data.get_dst_subset(edge, state)
        # A one-element container the memlet does not name is read or written whole (``t -> exit: out[0] (Max)``)
        src = src or MapFission.whole_single_element(state, edge.src)
        dst = dst or MapFission.whole_single_element(state, edge.dst)
        if src is None or dst is None:
            return None
        src_sizes = [sz for sz in src.size() if sz != 1]
        if src_sizes != [sz for sz in dst.size() if sz != 1]:
            return None
        params = [f"__fission_copy_{i}" for i in range(len(src_sizes))]

        def element(subset):
            idx, k = [], 0
            for (begin, _end, step), size in zip(subset.ranges, subset.size()):
                if size == 1:
                    idx.append((begin, begin, 1))
                else:
                    i = begin + symbolic.pystr_to_symbolic(params[k]) * step
                    idx.append((i, i, 1))
                    k += 1
            return subsets.Range(idx)

        ranges = [(p, subsets.Range([(0, sz - 1, 1)])) for p, sz in zip(params, src_sizes)]
        return ranges, element(src), element(dst)

    @staticmethod
    def whole_single_element(state, node) -> subsets.Range | None:
        """All of the one-element container ``node`` accesses, or ``None`` for anything else."""
        if not isinstance(node, nodes.AccessNode) or state.sdfg.arrays[node.data].total_size != 1:
            return None
        return subsets.Range.from_array(state.sdfg.arrays[node.data])

    @staticmethod
    def copy_as_map(state, edge) -> None:
        """Replaces the copy ``edge`` by an elementwise copy map, a component fission can replicate per iteration. A
        copy of one element is a tasklet."""
        ranges, src_element, dst_element = MapFission._copy_indices(state, edge)
        path = state.memlet_path(edge)
        src_data, dst_data = path[0].src.data, path[-1].dst.data
        tasklet = state.add_tasklet("fission_copy", {"__inp"}, {"__out"}, "__out = __inp")
        if not ranges:
            state.add_edge(edge.src, edge.src_conn, tasklet, "__inp", mm.Memlet(data=src_data, subset=src_element))
            written = mm.Memlet(data=dst_data, subset=dst_element, wcr=edge.data.wcr)
            state.add_edge(tasklet, "__out", edge.dst, edge.dst_conn, written)
            state.remove_edge(edge)
            return
        me, mx = state.add_map("fission_copy", {p: str(r) for p, r in ranges})
        state.add_memlet_path(
            edge.src,
            me,
            tasklet,
            memlet=mm.Memlet(data=src_data, subset=src_element),
            src_conn=edge.src_conn,
            dst_conn="__inp",
        )
        state.add_memlet_path(
            tasklet,
            mx,
            edge.dst,
            memlet=mm.Memlet(data=dst_data, subset=dst_element, wcr=edge.data.wcr),
            src_conn="__out",
            dst_conn=edge.dst_conn,
        )
        state.remove_edge(edge)

    def _misordered_lifted_copies(self, graph, sdfg, nsdfg: sd.SDFG | None, states, border_arrays) -> list:
        """``(state, edge)`` for each copy fission would lift with its dimensions paired out of order."""
        map_node = self.map_entry
        params = list(map_node.map.params)
        if nsdfg is None:
            scope, boundary = graph.scope_dict(), (map_node, graph.exit_node(map_node))
            edges = [e for e in graph.scope_subgraph(map_node).edges() if scope[e.src] is map_node or e.src is map_node]
            # A transient filled the same in every iteration stays unwidened, so no copy into it pairs dimensions
            body = graph.scope_subgraph(map_node, include_entry=False, include_exit=False)
            widened = border_arrays - MapFission.iteration_invariant_copies(graph, map_node, body, border_arrays)
            widened -= MapFission.iteration_disjoint_arrays(graph, map_node, body, border_arrays)
            return [(graph, e) for e in self.misordered_copies(graph, edges, widened, params, boundary)]

        outer = {e.dst_conn: e.data for e in graph.in_edges(self.nested_sdfg)}
        outer |= {e.src_conn: e.data for e in graph.out_edges(self.nested_sdfg)}

        def placed(name: str, subset: subsets.Range) -> subsets.Range:
            if name not in outer or outer[name].is_empty():
                return subset
            inner_desc, outer_desc = nsdfg.arrays[name], sdfg.arrays[outer[name].data]
            if inner_desc.is_equivalent(outer_desc):
                return subset
            inner = mm.Memlet(data=name, subset=dcpy(subset))
            inner.subset.offset(inner_desc.offset, False)
            return helpers.unsqueeze_memlet(
                inner, helpers.window_as_counted(outer[name], inner_desc, outer_desc)
            ).subset

        found = []
        for st in states:
            scope = st.scope_dict()
            edges = [e for e in st.edges() if scope[e.src] is None]
            found += [(st, e) for e in self.misordered_copies(st, edges, border_arrays, params, placed=placed)]
        return found

    @staticmethod
    def inner_parameters(nsdfg_node: nodes.NestedSDFG, params: list[str]) -> OrderedSet[str]:
        """The names the map parameters ``params`` have inside ``nsdfg_node``: each parameter, and each inner symbol the
        nest binds to exactly one of them (``j := i``)."""
        return OrderedSet(params) | OrderedSet(
            inner for inner, outer in nsdfg_node.symbol_mapping.items() if str(outer) in params
        )

    @staticmethod
    def remove_iteration_slice_views(nsdfg: sd.SDFG, params: list[str]) -> bool:
        """Folds every view in ``nsdfg`` whose window moves with the map parameters into the memlets that use it, as
        fission widens the containers it reaches but not such a window. Returns whether all of them were folded."""
        from dace.transformation.dataflow.redundant_array import RemoveSliceView  # Avoid import loop

        cfg_list_current = False
        removed = False
        for state in nsdfg.states():
            for node in list(state.data_nodes()):
                if not isinstance(node.desc(nsdfg), dt.View):
                    continue
                view_edge = sdutil.get_view_edge(state, node)
                if view_edge is None or not set(params) & set(map(str, view_edge.data.free_symbols)):
                    continue
                # A copied or re-nested SDFG keeps a stale CFG list, which matching a transformation reads
                if not cfg_list_current:
                    nsdfg.reset_cfg_list()
                    cfg_list_current = True
                if not RemoveSliceView.can_be_applied_to(nsdfg, view=node):
                    return False
                RemoveSliceView.apply_to(nsdfg, view=node, verify=False, annotate=False)
                removed = True
        if removed:
            propagate_memlets_sdfg(nsdfg)
        return True

    @staticmethod
    def widen_integrated_connectors(nsdfg_node: nodes.NestedSDFG, state, widened: dict, idx: list, ptypes: dict):
        """Widens the connectors of ``nsdfg_node`` that share the coordinates of a container fission widened.

        ``widened`` maps each widened container to ``(old descriptor, new descriptor, scalar-like)``. A connector whose
        descriptor equals the old one indexes the container directly, so it takes the new descriptor and every memlet
        inside gets the map indices ``idx`` in front, recursively.
        """
        inner_sdfg = nsdfg_node.sdfg
        inner_widened = {}
        for e in state.all_edges(nsdfg_node):
            conn = e.dst_conn if e.dst is nsdfg_node else e.src_conn
            if e.data.data not in widened or conn is None or conn not in inner_sdfg.arrays or conn in inner_widened:
                continue
            old, new, scalar_like = widened[e.data.data]
            inner = inner_sdfg.arrays[conn]
            if inner.transient or not inner.is_equivalent(old):
                continue
            desc = dcpy(new)
            desc.transient = False
            inner_sdfg.arrays[conn] = desc
            inner_widened[conn] = (inner, desc, scalar_like)
        if not inner_widened:
            return
        for p, ptype in ptypes.items():
            if p not in nsdfg_node.symbol_mapping:
                nsdfg_node.symbol_mapping[p] = p
            if p not in inner_sdfg.symbols:
                inner_sdfg.add_symbol(p, ptype)

        def widen(subset: subsets.Range, scalar_like: bool) -> subsets.Range:
            prefix = [(i, i, 1) for i in idx]
            return subsets.Range(prefix if scalar_like else prefix + subset.ranges)

        for inner_state in inner_sdfg.states():
            for e in inner_state.edges():
                if e.data.is_empty():
                    continue
                if e.data.data in inner_widened:
                    e.data.subset = widen(e.data.subset, inner_widened[e.data.data][2])
                # ``other_subset`` indexes the container at the other end of a copy, which is widened on its own. Left
                # unset it means that whole container, and a widened one holds every iteration's slot.
                path = inner_state.memlet_path(e)
                src, dst = path[0].src, path[-1].dst
                if not isinstance(src, nodes.AccessNode) or not isinstance(dst, nodes.AccessNode):
                    continue
                other = dst.data if src.data == e.data.data else src.data
                if other in inner_widened:
                    old, _, scalar_like = inner_widened[other]
                    other_subset = e.data.other_subset
                    if other_subset is None:
                        other_subset = subsets.Range.from_array(old)
                    e.data.other_subset = widen(other_subset, scalar_like)
            for node in inner_state.nodes():
                if isinstance(node, nodes.NestedSDFG):
                    MapFission.widen_integrated_connectors(node, inner_state, inner_widened, idx, ptypes)
        MapFission.widen_control_flow_reads(inner_sdfg, inner_widened, idx)

    @staticmethod
    def widen_control_flow_reads(body: sd.SDFG, widened: dict, idx: list) -> None:
        """Index the reads of widened containers in the conditions and assignments of ``body`` by the map indices
        ``idx``, as :meth:`widen_integrated_connectors` does for memlets: a condition reading ``j`` reads ``j[i]``."""
        prefix = [ast.parse(symbolic.symstr(i), mode="eval").body for i in idx]

        class Widen(ast.NodeTransformer):
            def visit_Subscript(self, node: ast.Subscript):
                if not isinstance(node.value, ast.Name) or node.value.id not in widened:
                    return self.generic_visit(node)
                old = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
                node.slice = ast.Tuple([*prefix, *([] if widened[node.value.id][2] else old)], ast.Load())
                return node

            def visit_Name(self, node: ast.Name):
                if node.id not in widened:
                    return node
                return ast.Subscript(node, ast.Tuple(list(prefix), ast.Load()), ast.Load())

        def rewrite(code: str) -> str:
            tree = ast.parse(code)
            if not any(isinstance(n, ast.Name) and n.id in widened for n in ast.walk(tree)):
                return code
            return ast.unparse(ast.fix_missing_locations(Widen().visit(tree)))

        for region in body.all_control_flow_regions():
            codes = (
                [cond for cond, branch in region.branches if cond is not None]
                if isinstance(region, ConditionalBlock)
                else []
            )
            if isinstance(region, LoopRegion):
                codes.append(region.loop_condition)
            codes.extend(edge.data.condition for edge in region.edges())
            for code in codes:
                code.as_string = rewrite(code.as_string)
            for edge in region.edges():
                edge.data.assignments = {k: rewrite(v) for k, v in edge.data.assignments.items()}

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        # Avoid import loop
        from dace.transformation.passes.analysis import loop_analysis

        map_node = self.map_entry
        nsdfg_node = None
        # The names in the body whose value follows a parameter of the map
        parameter_symbols = set(map_node.map.params)

        # If the map is dynamic-ranged, the resulting border arrays would be
        # dynamically sized
        if sd.has_dynamic_map_inputs(graph, map_node):
            return False

        if expr_index == 0:  # Map with subgraph
            subgraphs = [graph.scope_subgraph(map_node, include_entry=False, include_exit=False)]
        else:  # Map with nested SDFG
            nsdfg_node = self.nested_sdfg
            # Make sure there are no other internal nodes in the map, but the access nodes it leaves through
            if len({e.dst for e in graph.out_edges(map_node)}) > 1:
                return False
            map_exit = graph.exit_node(map_node)
            reductions = self.reduction_nodes(graph, nsdfg_node, map_exit)
            if any(e.dst is not map_exit and e.dst not in reductions for e in graph.out_edges(nsdfg_node)):
                return False
            inner_params = self.inner_parameters(nsdfg_node, map_node.map.params)
            parameter_symbols |= {
                inner
                for inner, outer in nsdfg_node.symbol_mapping.items()
                if not parameter_symbols.isdisjoint(symbolic.free_symbols_and_functions(outer))
            }

            # Fissioning a component across a conditional needs the branch
            # condition replicated into each fissioned map, currently not supported.
            if not self.conditionals_stay_whole(nsdfg_node.sdfg, set(inner_params)):
                return False

            reduced = OrderedSet(
                e.src_conn
                for e in graph.out_edges(nsdfg_node)
                if (e.data.wcr if e.dst is map_exit else any(o.data.wcr for o in graph.out_edges(e.dst)))
            )
            if reduced and not self.written_once_unread(nsdfg_node.sdfg, reduced):
                return False

            if len(nsdfg_node.sdfg.nodes()) == 1:
                child = nsdfg_node.sdfg.nodes()[0]
                conditions: list[CodeBlock] = []
                if isinstance(child, LoopRegion):
                    conditions.append(child.loop_condition)
                elif isinstance(child, ConditionalBlock):
                    for c, _ in child.branches:
                        if c is not None:
                            conditions.append(c)
                for cond in conditions:
                    if any(p in cond.get_free_symbols() for p in inner_params):
                        return False
                    for s in cond.get_free_symbols():
                        for e in graph.edges_by_connector(self.nested_sdfg, s):
                            if any(p in e.data.free_symbols for p in map_node.map.params):
                                return False
                    if any(p in cond.get_free_symbols() for p in inner_params):
                        return False
            # Reject if any interstate edge inside the nested SDFG has an
            # assignment that depends on the map iterator, either directly or
            # through a nested-SDFG input connector whose incoming memlet
            # subset references a map parameter. Such assignments cannot be
            # safely hoisted out of the fissioned maps.
            map_params = set(map_node.map.params)
            inputs_dep_on_map = set()
            for e in graph.out_edges(map_node):
                if e.dst is self.nested_sdfg and e.dst_conn is not None and e.data.subset is not None:
                    if any(str(s) in map_params for s in e.data.subset.free_symbols):
                        inputs_dep_on_map.add(e.dst_conn)

            # The Fortran frontend lowers ``a(idx(i))`` to a NestedSDFG that
            # first loads ``idx(i)`` into an internal transient and then
            # assigns it to an indirection symbol on an interstate edge
            # (``__sym = __tmp``). The assignment RHS is the transient, not
            # the iterator-indexed input, so a one-hop check misses the
            # dependence. Taint the input connectors whose incoming memlet
            # references a map parameter and propagate the taint forward
            # through every NestedSDFG state's dataflow: any AccessNode
            # written (transitively) from a tainted source is itself tainted.
            # An interstate assignment naming any tainted container cannot be
            # hoisted out of the fissioned maps either.
            tainted = set(inputs_dep_on_map)
            changed = True
            while changed:
                changed = False
                for st in nsdfg_node.sdfg.states():
                    for e in st.edges():
                        src_name = e.src.data if isinstance(e.src, nodes.AccessNode) else None
                        dst_name = e.dst.data if isinstance(e.dst, nodes.AccessNode) else None
                        # An access node feeding a code node taints that
                        # code node's other outputs only transitively via the
                        # access nodes they write; track tainted data names.
                        carried = e.data.data
                        feeds_tainted = (src_name in tainted) or (carried in tainted)
                        if not feeds_tainted and isinstance(e.src, nodes.CodeNode):
                            # A tasklet/nested node is tainted if any of its
                            # incoming access nodes are tainted.
                            feeds_tainted = any(
                                isinstance(ie.src, nodes.AccessNode) and ie.src.data in tainted
                                for ie in st.in_edges(e.src)
                            )
                        if feeds_tainted:
                            for nm in (dst_name, carried):
                                if nm is not None and nm not in tainted:
                                    tainted.add(nm)
                                    changed = True

            for ise in nsdfg_node.sdfg.all_interstate_edges():
                assign_free = set()
                for expr in ise.data.assignments.values():
                    try:
                        assign_free.update(str(s) for s in pystr_to_symbolic(expr).free_symbols)
                    except Exception:
                        pass
                if assign_free & map_params or assign_free & set(inner_params):
                    return False
                if assign_free & inputs_dep_on_map:
                    return False
                if assign_free & tainted:
                    return False

            # Every check above only reads; the nesting below rewrites, so it runs on a copy.
            nsdfg_node = dcpy(nsdfg_node)
            helpers.nest_sdfg_control_flow(nsdfg_node.sdfg)
            if not self.remove_iteration_slice_views(nsdfg_node.sdfg, list(map_node.map.params)):
                return False

            subgraphs = list(nsdfg_node.sdfg.nodes())

        # Test subgraphs
        border_arrays = set()
        total_components = []
        for sg in subgraphs:
            snodes = sg.nodes()
            components = self._components(sg)
            # Rejects an ordering edge out of a component: it carries no data to widen
            if any(
                e.data.is_empty() and isinstance(e.dst, nodes.CodeNode)
                for first, out in components
                for e in sg.out_edges(out)
            ):
                return False
            # Test that the subgraphs have more than one computational component
            if expr_index == 0 and len(snodes) > 0 and len(components) <= 1:
                return False

            # Test that the components are connected by transients that are not
            # used anywhere else
            border_arrays |= self._border_arrays(
                nsdfg_node.sdfg if expr_index == 1 else sdfg, sg if expr_index == 1 else graph, sg
            )
            total_components.append(components)

            # In nested SDFGs and subgraphs, ensure none of the border
            # values are non-transients
            for array in border_arrays:
                if expr_index == 0:
                    ndesc = sdfg.arrays[array]
                else:
                    ndesc = nsdfg_node.sdfg.arrays[array]

                if ndesc.transient is False:
                    return False

                # A View owns no storage, so fission cannot widen it by the map extent.
                if isinstance(ndesc, dt.View):
                    return False

                # Between the new maps the parameters have no value, so no array sized by one can live there
                if loop_analysis.sized_by(ndesc, parameter_symbols):
                    return False

            # In subgraphs, make sure transients are not used/allocated
            # in other scopes or states
            if expr_index == 0:
                # Find all nodes not in subgraph
                not_subgraph = {n.data for n in graph.nodes() if n not in snodes and isinstance(n, nodes.AccessNode)}
                not_subgraph.update(
                    {n.data for s in sdfg.states() if s != graph for n in s.nodes() if isinstance(n, nodes.AccessNode)}
                )

                invariant = MapFission.iteration_invariant_copies(graph, map_node, sg, border_arrays)
                disjoint = MapFission.iteration_disjoint_arrays(graph, map_node, sg, border_arrays)
                # Any border transient fission will widen (prepending map dimensions to its descriptor) must have no
                # accesses outside the fissioned map, because only memlets inside the subgraph are updated.
                if (border_arrays - invariant - disjoint) & not_subgraph:
                    return False

                # Unless kept unwidened, which leaves those other uses as they are
                not_subgraph -= disjoint
                for _, component_out in components:
                    for e in sg.out_edges(component_out):
                        # A global output keeps its subset in every fissioned map, so other uses of it stay valid
                        if isinstance(e.dst, nodes.AccessNode) and sdfg.arrays[e.dst.data].transient:
                            if e.dst.data in not_subgraph:
                                return False

                # A View between the components would stay bound by the removed map's parameters outside the new maps,
                # and widening it would rebind it: one descriptor holds one binding.
                if any(
                    isinstance(n, nodes.AccessNode) and isinstance(sdfg.arrays[n.data], dt.View)
                    for n in sg.scope_children()[None]
                ):
                    return False

                # A border transient filled by a copy from outside the map is widened by the map extent and the
                # copy moves out of the map. A copy reading the same element in every iteration instead keeps the
                # transient as it is (see ``iteration_invariant_copies``); one that reads with only some of the
                # map parameters would have to broadcast, which one copy cannot express.
                params = set(map_node.map.params)
                for e in graph.out_edges(map_node):
                    if (
                        isinstance(e.dst, nodes.AccessNode)
                        and e.dst.data in border_arrays
                        and e.dst.data not in invariant
                        and not e.data.is_empty()
                    ):
                        src_subset = e.data.get_src_subset(e, graph)
                        if src_subset is None or not params <= {str(s) for s in src_subset.free_symbols}:
                            return False

        if expr_index == 1 and not self.fission_makes_progress(subgraphs, total_components):
            return False

        # A copy between a border transient and another container leaves the new maps whole; widening the transient
        # by the map dimensions in front must not pair them with other dimensions of that container. ``apply`` turns
        # such a copy into an elementwise copy map, which needs the two subsets to pair their dimensions in order
        nsdfg = nsdfg_node.sdfg if expr_index == 1 else None
        for state, e in self._misordered_lifted_copies(graph, sdfg, nsdfg, subgraphs, border_arrays):
            if self._copy_indices(state, e) is None:
                return False

        return True

    @staticmethod
    def conditionals_stay_whole(body: sd.SDFG, blocked: OrderedSet[str] | set[str]) -> bool:
        """Whether every conditional in a nested-SDFG body can stay whole in one fissioned map.

        Fission nests each top-level region of the body whole, so a ``ConditionalBlock`` lands in one map with all
        its branches and no component is split across it. That is only sound while its conditions mean the same in
        that map: they must read neither a map parameter nor a symbol the body assigns on an interstate edge (the
        assignment would end up in another map). Both are followed into nested SDFGs through their symbol mappings
        and connectors. A container the body writes may be read: it is a border array, widened by the map, and
        :meth:`widen_control_flow_reads` indexes the condition's read of it by the map indices.

        :param body: The nested SDFG that is the body of the map (or a nested SDFG inside it).
        :param blocked: The names in ``body`` whose value may differ between the fissioned maps: the map parameters,
                        and for a nested SDFG the symbols and connectors mapped from them.
        :returns: ``False`` if a conditional in ``body`` reads a blocked name.
        """
        blocked = set(blocked) | {name for edge in body.all_interstate_edges() for name in edge.data.assignments}
        for block in body.all_control_flow_blocks():
            if isinstance(block, ConditionalBlock) and any(
                {str(sym) for sym in cond.get_free_symbols()} & blocked for cond, region in block.branches if cond
            ):
                return False
        for state in body.states():
            for node in state.nodes():
                if isinstance(node, nodes.NestedSDFG):
                    mapped = {
                        inner
                        for inner, outer in node.symbol_mapping.items()
                        if {str(sym) for sym in pystr_to_symbolic(str(outer)).free_symbols} & blocked
                    }
                    mapped |= {e.dst_conn for e in state.in_edges(node) if e.dst_conn and e.data.data in blocked}
                    if not MapFission.conditionals_stay_whole(node.sdfg, mapped):
                        return False
        return True

    @staticmethod
    def fission_makes_progress(subgraphs, total_components) -> bool:
        """Whether fissioning a nested SDFG would yield anything other than its input.

        Fission replicates the map around each state of the nested SDFG. Two shapes produce no change, and
        both then re-match on the result, so ``apply_transformations_repeated`` never reaches a fixpoint:

        * NO state does anything -- there is nothing to replicate the map around.
        * ONE state does something, and that is a single nested SDFG. That is what
          ``nest_sdfg_control_flow`` makes of a control-flow region, so apply rebuilds the same
          map-around-nested-SDFG one nesting level deeper (TSVC s1119 renested ~490 times before
          hitting the recursion limit).

        A state of plain copies, with no code node, still does something: the map is replicated around it.
        """
        working = [components for sg, components in zip(subgraphs, total_components) if sg.number_of_nodes() > 0]
        if not working:
            return False
        if len(working) > 1:
            return True
        return not (len(working[0]) == 1 and all(isinstance(n, nodes.NestedSDFG) for n in working[0][0]))

    @staticmethod
    def scope_reductions(graph: sd.SDFGState, map_entry: nodes.MapEntry) -> list[tuple[Reduce, sd.SDFGState, int]]:
        """Each reduction with explicit axes in the scope of ``map_entry``, nested SDFGs included, with its state and
        the number of dimensions it reads."""
        found = []
        for node in graph.scope_subgraph(map_entry).nodes():
            inside = node.sdfg.all_nodes_recursive() if isinstance(node, nodes.NestedSDFG) else [(node, graph)]
            found.extend(
                (inner, state, len(state.in_edges(inner)[0].data.subset))
                for inner, state in inside
                if isinstance(inner, Reduce) and inner.axes is not None
            )
        return found

    def apply(self, graph: sd.SDFGState, sdfg: sd.SDFG):
        map_entry = self.map_entry
        reductions = MapFission.scope_reductions(graph, map_entry)
        map_exit = graph.exit_node(map_entry)
        nsdfg_node: nodes.NestedSDFG | None = None

        # Obtain subgraph to perform fission to
        if self.expr_index == 0:  # Map with subgraph
            subgraphs = [(graph, graph.scope_subgraph(map_entry, include_entry=False, include_exit=False))]
            parent = sdfg
        else:  # Map with nested SDFG
            nsdfg_node = self.nested_sdfg
            MapFission.fold_reduction_nodes(graph, nsdfg_node, map_exit)
            # Removing a node renumbers the state: bind the match to the nodes themselves
            self.subgraph.update({MapFission.map_entry: map_entry, MapFission.nested_sdfg: nsdfg_node})
            helpers.nest_sdfg_control_flow(nsdfg_node.sdfg)
            MapFission.remove_iteration_slice_views(nsdfg_node.sdfg, list(map_entry.map.params))
            subgraphs = [(state, state) for state in nsdfg_node.sdfg.nodes()]
            parent = nsdfg_node.sdfg
            parent_sdfg = parent.parent_sdfg
        # Copies fission cannot lift without pairing dimensions out of order are replicated per iteration instead
        states = [state for state, _ in subgraphs]
        border_arrays = set()
        for state, subgraph in subgraphs:
            border_arrays |= MapFission._border_arrays(
                parent if self.expr_index == 1 else sdfg, state if self.expr_index == 1 else graph, subgraph
            )
        nsdfg = parent if self.expr_index == 1 else None
        misordered = self._misordered_lifted_copies(graph, sdfg, nsdfg, states, border_arrays)
        for state, e in misordered:
            MapFission.copy_as_map(state, e)
        if misordered and self.expr_index == 0:
            subgraphs = [(graph, graph.scope_subgraph(map_entry, include_entry=False, include_exit=False))]

        modified_arrays = set()
        scalar_like_arrays = set()
        widened = {}  # Container -> (descriptor before widening, after, scalar-like)

        # Get map information
        outer_map: nodes.Map = map_entry.map
        # Typed before the rewiring below, which leaves the scopes unresolvable until it is done
        ptypes = map_entry.new_symbols(sdfg, graph, graph.symbols_defined_at(map_entry))
        ptypes = {p: ptypes[p] for p in outer_map.params}
        # Border-transient extent equals the iteration count per dimension.
        # Memlets that index border transients are normalized to
        # `py_floor(p - iMin, step)` so the squeezed array remains in-bounds
        # for strided maps. Symbolic steps are assumed non-negative.
        # `/` would be RATIONAL division: sympy distributes `(p - 1)/2` into
        # `p/2 - 1/2`, and the surviving `1/2` both makes the index non-integer
        # (C: "array subscript is not an integer") and shifts it by half an
        # element. py_floor stays integral and agrees on every iterated value.
        mapsize = outer_map.range.size()
        squeezed_idx = [
            py_floor(pystr_to_symbolic(p) - iMin, step)
            for p, (iMin, _iMax, step) in zip(outer_map.params, outer_map.range.ranges)
        ]

        # Add new symbols from outer map to nested SDFG
        # Add new symbols also from the adjacent edge subsets and the data descriptors they carry.
        if self.expr_index == 1:
            map_syms = outer_map.range.free_symbols
            for edge in graph.out_edges(map_entry):
                if edge.data.data:
                    map_syms.update(edge.data.subset.free_symbols)
                if edge.data.data in parent_sdfg.arrays:
                    map_syms.update(parent_sdfg.arrays[edge.data.data].free_symbols)
            for edge in graph.in_edges(map_exit):
                if edge.data.data:
                    map_syms.update(edge.data.subset.free_symbols)
                if edge.data.data in parent_sdfg.arrays:
                    map_syms.update(parent_sdfg.arrays[edge.data.data].free_symbols)
            # Only symbols the ENCLOSING scope actually defines can be mapped in. A map parameter is
            # scope-defined: it exists inside its own map and nowhere else, so once a map has been
            # pushed into a nested SDFG its iterator must appear in neither the free symbols nor the
            # symbol mapping of anything outside it. Mapping one anyway makes it free at the parent
            # boundary, whose mapping nothing then fills in -- an invalid SDFG that MapFission
            # re-creates on every reapplication (TSVC s1119: 491 applications, ~490 levels deep).
            # Indexing symbols_defined_at directly also raised KeyError for exactly this case
            # (TSVC s114: `KeyError: '_loop_it_0'`).
            defined_at_node = graph.symbols_defined_at(nsdfg_node)
            for sym in map_syms:
                symname = str(sym)
                if symname in outer_map.params:
                    continue
                if symname not in nsdfg_node.symbol_mapping.keys():
                    if symname not in defined_at_node:
                        continue
                    nsdfg_node.symbol_mapping[symname] = sym
                    dtype = defined_at_node[symname]
                    if symname in nsdfg_node.sdfg.symbols:
                        nsdfg_node.sdfg.set_symbol_type(symname, dtype)
                    else:
                        nsdfg_node.sdfg.add_symbol(symname, dtype)

            # A nest binding a parameter under another name (``j := i``) uses the parameter's own name inside, where
            # the fissioned maps define it
            for inner, outer in list(nsdfg_node.symbol_mapping.items()):
                if str(outer) in outer_map.params and inner != str(outer):
                    nsdfg_node.sdfg.replace(inner, str(outer))
                    del nsdfg_node.symbol_mapping[inner]
                    if inner in nsdfg_node.sdfg.symbols:
                        nsdfg_node.sdfg.remove_symbol(inner)

            # Remove map symbols from nested mapping
            for name in outer_map.params:
                if str(name) in nsdfg_node.symbol_mapping:
                    del nsdfg_node.symbol_mapping[str(name)]
                if str(name) in nsdfg_node.sdfg.symbols:
                    nsdfg_node.sdfg.remove_symbol(str(name))

        for state, subgraph in subgraphs:
            # Facts where edges are propagated: around the map, or inside the nested SDFG
            facts = (
                SymbolResolver().facts_at(graph, map_entry)
                if self.expr_index == 0
                else SymbolResolver().facts_at(state)
            )
            components = MapFission._components(subgraph)
            # A border container may also feed a component, so it need not be a source or sink of the subgraph
            top_access = [n for n in subgraph.scope_children()[None] if isinstance(n, nodes.AccessNode)]

            # Collect external edges
            if self.expr_index == 0:
                external_edges_entry = list(state.out_edges(map_entry))
                external_edges_exit = list(state.in_edges(map_exit))
            else:
                # Ordering edges cross no boundary; counted as one, a happens-before edge into
                # an INPUT connector node reads as a write leaving the nested SDFG.
                external_edges_entry = [
                    e
                    for e in subgraph.edges()
                    if (
                        isinstance(e.src, nodes.AccessNode)
                        and not e.data.is_empty()
                        and not nsdfg_node.sdfg.arrays[e.src.data].transient
                    )
                ]
                external_edges_exit = [
                    e
                    for e in subgraph.edges()
                    if (
                        isinstance(e.dst, nodes.AccessNode)
                        and not e.data.is_empty()
                        and not nsdfg_node.sdfg.arrays[e.dst.data].transient
                    )
                ]

            # Enclosing scope of the fissioned map (``None`` if top-level).
            # The new per-component fission maps live in this scope, so
            # boundary edges are rewired through it instead of through the about-to-be-removed map.
            parent_entry = state.entry_node(map_entry) if self.expr_index == 0 else None
            parent_exit = state.exit_node(parent_entry) if parent_entry is not None else None

            # For each boundary edge, record the edge just outside the
            # original map so the new per-component maps can reconnect there.
            # For a data edge that is its memlet-path neighbour
            # (``path[eindex - 1]`` at entry, ``path[eindex + 1]`` at exit).
            # An empty dependency edge has a one-element path and thus no
            # outside edge: store ``None``.
            edge_to_outer = {}
            # The outer edge of each connector end of a body edge. A copy between two connector arrays is both an
            # entry and an exit edge, so ``edge_to_outer`` holds one of its two outer edges and the end that was not
            # recorded last would be corrected with the descriptor of the other
            outer_of_end = {}
            for edge in external_edges_entry:
                if self.expr_index == 0:
                    # Subgraphs use the corresponding outer map edges
                    path = state.memlet_path(edge)
                    eindex = path.index(edge)
                    edge_to_outer[edge] = path[eindex - 1] if eindex > 0 else None
                else:
                    outer_edge = next((e for e in graph.in_edges(nsdfg_node) if e.dst_conn == edge.src.data), None)
                    if outer_edge is None:
                        outer_edge = next(e for e in graph.out_edges(nsdfg_node) if e.src_conn == edge.src.data)
                    edge_to_outer[edge] = outer_edge
                    outer_of_end[(edge, edge.src)] = outer_edge

            for edge in external_edges_exit:
                if self.expr_index == 0:
                    path = state.memlet_path(edge)
                    eindex = path.index(edge)
                    edge_to_outer[edge] = path[eindex + 1] if eindex + 1 < len(path) else None
                else:
                    # Nested SDFGs use the internal map edges of the node
                    outer_edge = next(e for e in graph.out_edges(nsdfg_node) if e.src_conn == edge.dst.data)
                    edge_to_outer[edge] = outer_edge
                    outer_of_end[(edge, edge.dst)] = outer_edge

            # Collect all border arrays. For a nested SDFG, every state must update memlets of any transient widened
            # in another state (e.g. written at top-level in one state and read inside a map in another).
            if self.expr_index == 1:
                arrays = set(border_arrays)
            else:
                arrays = MapFission._border_arrays(sdfg, state, subgraph)
            handed_over = OrderedSet(sorted(arrays))
            if self.expr_index == 0:
                arrays -= MapFission.iteration_invariant_copies(state, map_entry, subgraph, arrays)
                arrays -= MapFission.iteration_disjoint_arrays(state, map_entry, subgraph, arrays)
            scalars = defaultdict(list)
            for component_in, component_out in components:
                for e in subgraph.out_edges(component_out):
                    if isinstance(e.dst, nodes.CodeNode):
                        scalars[e.data.data].append(e)

            # Create new arrays for scalars
            for scalar, edges in scalars.items():
                desc = parent.arrays[scalar]
                parent.remove_data(scalar, validate=False)
                name, newdesc = parent.add_transient(
                    scalar,
                    mapsize,
                    desc.dtype,
                    MapFission.storage_outside(outer_map, desc.storage),
                    lifetime=desc.lifetime,
                    debuginfo=desc.debuginfo,
                    allow_conflicts=desc.allow_conflicts,
                    find_new_name=True,
                )

                # Add extra nodes in component boundaries
                for edge in edges:
                    anode = state.add_access(name)
                    sbs = subsets.Range([(idx, idx, 1) for idx in squeezed_idx])
                    state.add_edge(
                        edge.src,
                        edge.src_conn,
                        anode,
                        None,
                        mm.Memlet.simple(name, sbs, num_accesses=outer_map.range.num_elements()),
                    )
                    state.add_edge(
                        anode,
                        None,
                        edge.dst,
                        edge.dst_conn,
                        mm.Memlet.simple(name, sbs, num_accesses=outer_map.range.num_elements()),
                    )
                    state.remove_edge(edge)

            # Add extra maps around components
            new_map_entries = []
            # Each new entry's exit, kept: the scopes cannot be walked to find it while the outer map is still there
            new_map_exits: dict[nodes.MapEntry, nodes.MapExit] = {}
            for component_in, component_out in components:
                me, mx = state.add_map(
                    outer_map.label + "_fission",
                    [(p, "0:1") for p in outer_map.params],
                    outer_map.schedule,
                    unroll=outer_map.unroll,
                )

                # Add dynamic input connectors
                for conn in map_entry.in_connectors:
                    if not conn.startswith("IN_"):
                        me.add_in_connector(conn)

                me.map.range = dcpy(outer_map.range)
                new_map_entries.append(me)
                new_map_exits[me] = mx

                # Reconnect edges through new map
                conn_idx = 0
                for e in state.in_edges(component_in):
                    if e.data.data:
                        in_conn = f"IN_{conn_idx}"
                        out_conn = f"OUT_{conn_idx}"
                        conn_idx += 1
                        me.add_in_connector(in_conn)
                        me.add_out_connector(out_conn)
                    else:
                        in_conn = None
                        out_conn = None
                    state.add_edge(me, out_conn, e.dst, e.dst_conn, dcpy(e.data))
                    # Reconnect inner edges at source directly to external nodes
                    if self.expr_index == 0 and e in external_edges_entry:
                        outer = edge_to_outer[e]
                        if outer is None:
                            # Empty dependency edge: keep the
                            # new map inside the enclosing scope via an empty
                            # edge instead of aliasing the removed map_entry.
                            if parent_entry is not None:
                                state.add_edge(parent_entry, None, me, None, mm.Memlet())
                        else:
                            state.add_edge(outer.src, outer.src_conn, me, in_conn, dcpy(outer.data))
                    else:
                        state.add_edge(e.src, e.src_conn, me, in_conn, dcpy(e.data))
                    state.remove_edge(e)
                # Empty memlet edge in nested SDFGs
                if state.in_degree(component_in) == 0:
                    state.add_edge(me, None, component_in, None, mm.Memlet())

                conn_idx = 0
                for e in state.out_edges(component_out):
                    if e.data.data:
                        in_conn = f"IN_{conn_idx}"
                        out_conn = f"OUT_{conn_idx}"
                        conn_idx += 1
                        mx.add_in_connector(in_conn)
                        mx.add_out_connector(out_conn)
                    else:
                        in_conn = None
                        out_conn = None
                    state.add_edge(e.src, e.src_conn, mx, in_conn, dcpy(e.data))
                    # Reconnect inner edges at sink directly to external nodes
                    if self.expr_index == 0 and e in external_edges_exit:
                        outer = edge_to_outer[e]
                        if outer is None:
                            # Empty dependency edge: keep
                            # the new map inside the enclosing scope via an
                            # empty edge instead of aliasing the removed map_exit.
                            if parent_exit is not None:
                                state.add_edge(mx, None, parent_exit, None, mm.Memlet())
                        else:
                            state.add_edge(mx, out_conn, outer.dst, outer.dst_conn, dcpy(outer.data))
                    else:
                        written = state.add_edge(mx, out_conn, e.dst, e.dst_conn, dcpy(e.data))
                        # A reduction the removed map performed is now performed by the new map, inside
                        if self.expr_index == 1 and e in external_edges_exit and edge_to_outer[e].data.wcr:
                            for tree_edge in state.memlet_tree(written):
                                tree_edge.data.wcr = edge_to_outer[e].data.wcr
                    state.remove_edge(e)
                # Empty memlet edge in nested SDFGs
                if state.out_degree(component_out) == 0:
                    state.add_edge(component_out, None, mx, None, mm.Memlet())
            # Connect access nodes not in components directly to external nodes
            outside_border_edges = set()
            if self.expr_index == 0:
                for node in top_access:
                    for edge in state.in_edges(node):
                        outer_edge = edge_to_outer.get(edge)
                        if outer_edge is None:  # No outer feeder: nothing to rewire.
                            continue
                        # The added map dimensions are filled in below
                        new_edge = state.add_edge(
                            outer_edge.src, outer_edge.src_conn, edge.dst, edge.dst_conn, dcpy(edge.data)
                        )
                        outside_border_edges.add(new_edge)
                    for edge in state.out_edges(node):
                        outer_edge = edge_to_outer.get(edge)
                        if outer_edge is None:  # No outer consumer: nothing to rewire.
                            continue
                        new_edge = state.add_edge(
                            edge.src, edge.src_conn, outer_edge.dst, outer_edge.dst_conn, dcpy(outer_edge.data)
                        )
                        outside_border_edges.add(new_edge)

            # Augment arrays by prepending map dimensions
            for array in arrays:
                if array in modified_arrays:
                    continue
                desc = parent.arrays[array]
                old_desc = dcpy(desc)
                # Treat scalars and length-1 arrays as "scalar-like": their single
                # degenerate dimension is replaced by the map dims rather than
                # prepended, so the result is shape [extent] rather than
                # [extent, 1] (which produces zero-stride aliasing).
                scalar_like = isinstance(desc, dt.Scalar) or (
                    isinstance(desc, dt.Array) and len(desc.shape) == 1 and desc.shape[0] == 1
                )
                if isinstance(desc, dt.Scalar):
                    desc = dt.Array(
                        desc.dtype,
                        desc.shape,
                        desc.transient,
                        desc.allow_conflicts,
                        desc.storage,
                        desc.location,
                        desc.strides,
                        desc.offset,
                        False,
                        desc.lifetime,
                        0,
                        desc.debuginfo,
                        desc.total_size,
                        desc.start_offset,
                    )
                    parent.arrays[array] = desc

                if scalar_like:
                    desc.shape = list(mapsize)
                    strides = [1] * len(mapsize)
                    for i in range(len(mapsize) - 2, -1, -1):
                        strides[i] = strides[i + 1] * mapsize[i + 1]
                    desc.strides = strides
                    desc.total_size = reduce(lambda a, b: a * b, mapsize, 1)
                    desc.offset = [0] * len(mapsize)
                    scalar_like_arrays.add(array)
                else:
                    for sz in reversed(mapsize):
                        desc.strides = [desc.total_size] + list(desc.strides)
                        desc.total_size = desc.total_size * sz
                    desc.shape = list(mapsize) + list(desc.shape)
                    desc.offset = [0] * len(mapsize) + list(desc.offset)
                modified_arrays.add(array)
                widened[array] = (old_desc, desc, scalar_like)

            # A scalar that kept its form is still passed by value
            for array in handed_over:
                desc = parent.arrays[array]
                if desc.transient and not isinstance(desc, dt.Scalar):
                    desc.storage = MapFission.storage_outside(outer_map, desc.storage)

            # Fill scope connectors so that memlets can be tracked below
            state.fill_scope_connectors()

            # Correct connectors and memlets in nested SDFGs to account for
            # missing outside map
            if self.expr_index == 1:
                # NOTE: In the following scope dictionary, we mark the new MapEntries as existing in their own scope.
                # This makes it easier to detect edges that are outside the new Map scopes (after MapFission).
                scope_dict = state.scope_dict()
                for k, v in scope_dict.items():
                    if isinstance(k, nodes.MapEntry) and k in new_map_entries and v is None:
                        scope_dict[k] = k

                to_correct = [(e, e.src) for e in external_edges_entry] + [(e, e.dst) for e in external_edges_exit]
                corrected_nodes = set()
                corrected_edges: set[tuple[int, bool]] = set()
                for edge, node in to_correct:
                    if isinstance(node, nodes.AccessNode):
                        if node in corrected_nodes:
                            continue
                        corrected_nodes.add(node)

                        outer_edge = outer_of_end[(edge, node)]
                        desc = parent.arrays[node.data]

                        # Modify shape of internal array to match outer one
                        outer_desc = sdfg.arrays[outer_edge.data.data]
                        window = helpers.window_as_counted(outer_edge.data, desc, outer_desc)
                        # An integrated nested SDFG already uses the outer coordinate system, up to the ``offset``
                        # it may keep to name the origin of its index space (e.g., one-based indices)
                        already_integrated = desc.is_equivalent(outer_desc)
                        if isinstance(desc, dt.Scalar):
                            # A connector inside the nested SDFG has no binding edge, so keep the
                            # outer View's layout but not its View-ness.
                            inner_desc = outer_desc.as_array() if isinstance(outer_desc, dt.View) else dcpy(outer_desc)
                            parent.arrays[node.data] = inner_desc
                            desc = parent.arrays[node.data]
                            desc.transient = False
                        elif isinstance(desc, dt.Array):
                            desc.shape = outer_desc.shape
                            desc.strides = outer_desc.strides
                            desc.total_size = outer_desc.total_size

                        # Inside the nested SDFG, offset all memlets to include
                        # the offsets from within the map.
                        # NOTE: Relies on propagation to fix outer memlets
                        for internal_edge in state.all_edges(node):
                            for e in state.memlet_tree(internal_edge):
                                if e.data.is_empty():
                                    continue  # ordering edge: no subset
                                # A copy memlet naming the other container holds this node's side in ``other_subset``
                                on_other_subset = e.data.data != node.data and e.data.other_subset is not None
                                key = (id(e), on_other_subset)
                                if key in corrected_edges:
                                    continue
                                corrected_edges.add(key)
                                if not already_integrated:
                                    if on_other_subset:
                                        side = mm.Memlet(data=node.data, subset=dcpy(e.data.other_subset))
                                        side.subset.offset(desc.offset, False)
                                        e.data.other_subset = helpers.unsqueeze_memlet(side, window).subset
                                    else:
                                        e.data.subset.offset(desc.offset, False)
                                        e.data.subset = helpers.unsqueeze_memlet(e.data, window).subset
                                # NOTE: If the edge is outside of the new Map scope, then try to propagate it. This is
                                # needed for edges directly connecting AccessNodes, because the standard memlet
                                # propagation will stop at the first AccessNode outside the Map scope. For example, see
                                # `test.transformations.mapfission_test.MapFissionTest.test_array_copy_outside_scope`.
                                if not (scope_dict[e.src] and scope_dict[e.dst]):
                                    outside_border_edges.add(e)
                                    # Propagate only the subset of `node.data`; the other side of a copy is kept
                                    if on_other_subset:
                                        side = mm.Memlet(data=node.data, subset=e.data.other_subset)
                                        side = propagate_subset([side], desc, outer_map.params, outer_map.range, facts)
                                        e.data.other_subset = side.subset
                                    else:
                                        other_subset = e.data.other_subset
                                        e.data.other_subset = None
                                        e.data = propagate_subset(
                                            [e.data], desc, outer_map.params, outer_map.range, facts
                                        )
                                        e.data.other_subset = other_subset

                        # Only after offsetting memlets we can modify the
                        # overall offset. The memlets of an integrated nested SDFG were not offset, and still
                        # address the container through its own offset
                        if isinstance(desc, dt.Array) and not already_integrated:
                            desc.offset = outer_desc.offset

            # Fill in memlet trees for border transients
            # NOTE: Memlet propagation should run to correct the outer edges
            # NOTE: Edges rewired outside the new Map scopes cannot refer to the map parameters
            # A transient's size may be the over-approximation of a clipped tile; the other side of a copy is bounded
            # by the exact end of the map, and so is what the copy moves
            full_map_ranges = [(0, sz - 1, 1) for sz in outer_map.range.size_exact()]
            # A copy between two access nodes of the body is no component: it leaves the new maps like the
            # border edges do, so it spans all iterations instead of naming the removed map's parameters
            lifted_nodes = set(top_access)
            widened_edges: set[tuple[int, bool]] = set()
            for node in subgraph.nodes():
                if isinstance(node, nodes.AccessNode) and node.data in arrays:
                    is_scalar_like = node.data in scalar_like_arrays
                    for edge in state.all_edges(node):
                        for e in state.memlet_tree(edge):
                            if e.data.is_empty():
                                continue
                            # Prepend map dimensions to memlet
                            # NOTE: Do this only for the subset corresponding to `node.data`. If the edge is copying
                            # to/from another AccessNode, the other data may not need extra dimensions. For example, see
                            # `test.transformations.mapfission_test.MapFissionTest.test_array_copy_outside_scope`.
                            if e in outside_border_edges or (e.src in lifted_nodes and e.dst in lifted_nodes):
                                map_ranges = full_map_ranges
                                # The external subset may still name the out-of-scope map parameters
                                if (
                                    e.data.data != node.data
                                    and e.data.subset is not None
                                    and set(outer_map.params) & set(map(str, e.data.subset.free_symbols))
                                ):
                                    e.data.subset = propagate_subset(
                                        [e.data], parent.arrays[e.data.data], outer_map.params, outer_map.range, facts
                                    ).subset
                                # Likewise the other side of a copy that names ``node.data`` (``t[0] <- y[i]``)
                                other = e.src if e.dst is node else e.dst
                                if (
                                    e.data.data == node.data
                                    and e.data.other_subset is not None
                                    and isinstance(other, nodes.AccessNode)
                                    and set(outer_map.params) & set(map(str, e.data.other_subset.free_symbols))
                                ):
                                    e.data.other_subset = propagate_subset(
                                        [mm.Memlet(data=other.data, subset=e.data.other_subset)],
                                        parent.arrays[other.data],
                                        outer_map.params,
                                        outer_map.range,
                                        facts,
                                    ).subset
                            else:
                                map_ranges = [(idx, idx, 1) for idx in squeezed_idx]
                            if e.data.data == node.data:
                                if e.data.subset and (id(e), False) not in widened_edges:
                                    widened_edges.add((id(e), False))
                                    if is_scalar_like:
                                        e.data.subset = subsets.Range(map_ranges)
                                    else:
                                        e.data.subset = subsets.Range(map_ranges + e.data.subset.ranges)
                            elif e.data.other_subset and (id(e), True) not in widened_edges:
                                widened_edges.add((id(e), True))
                                if is_scalar_like:
                                    e.data.other_subset = subsets.Range(map_ranges)
                                else:
                                    e.data.other_subset = subsets.Range(map_ranges + e.data.other_subset.ranges)

        # If nested SDFG, reconnect nodes around map and modify memlets
        if self.expr_index == 1:
            for edge in graph.in_edges(map_entry):
                if edge.data.is_empty():
                    # an ordering edge carries no data: it now orders the nested SDFG that replaces the map
                    graph.add_nedge(edge.src, nsdfg_node, dcpy(edge.data))
                    continue
                if not edge.dst_conn or not edge.dst_conn.startswith("IN_"):
                    continue

                # Modify edge coming into nested SDFG to include entire array
                desc = sdfg.arrays[edge.data.data]
                edge.data.subset = subsets.Range.from_array(desc)
                edge.data.num_accesses = edge.data.subset.num_elements()

                # Find matching edge inside map
                for inner_edge in graph.out_edges_by_connector(map_entry, f"OUT_{edge.dst_conn[3:]}"):
                    graph.add_edge(edge.src, edge.src_conn, nsdfg_node, inner_edge.dst_conn, dcpy(edge.data))

            for edge in graph.out_edges(map_exit):
                if edge.data.is_empty():
                    graph.add_nedge(nsdfg_node, edge.dst, dcpy(edge.data))
                    continue
                # Modify edge coming out of nested SDFG to include entire array
                desc = sdfg.arrays[edge.data.data]
                edge.data.subset = subsets.Range.from_array(desc)

                # Find matching edge inside map
                for inner_edge in graph.in_edges_by_connector(map_exit, f"IN_{edge.src_conn[4:]}"):
                    graph.add_edge(nsdfg_node, inner_edge.src_conn, edge.dst, edge.dst_conn, dcpy(edge.data))

        if self.expr_index == 0:
            # An ordering edge into the removed map (a writer the map must follow) or out of it orders every map that
            # replaces it: dropped, the parts race the writer (qe_regterg's zero fill against the copy into it)
            for edge in graph.in_edges(map_entry):
                if edge.data.is_empty():
                    for entry in new_map_entries:
                        graph.add_nedge(edge.src, entry, dcpy(edge.data))
            for edge in graph.out_edges(map_exit):
                if edge.data.is_empty():
                    for entry in new_map_entries:
                        graph.add_nedge(new_map_exits[entry], edge.dst, dcpy(edge.data))

        # Remove outer map
        graph.remove_nodes_from([map_entry, map_exit])

        # A connector sharing the coordinates of a widened container is widened alike; one selecting a window of it
        # becomes a view of it. Integration resolves the symbols defined at each node, which needs well-formed scopes:
        # the outer map must be gone first
        for state in parent.states():
            for node in state.nodes():
                if isinstance(node, nodes.NestedSDFG) and any(
                    e.data.data in modified_arrays for e in state.all_edges(node)
                ):
                    MapFission.widen_integrated_connectors(node, state, widened, squeezed_idx, ptypes)
                    node.integrate_into_parent()

        # A container fission widens gets the map dimensions in front, and the axes a reduction folds count them
        for node, state, rank in reductions:
            added = len(state.in_edges(node)[0].data.subset) - rank
            if added:
                node.axes = [axis + added for axis in node.axes]

        # NOTE: It is better to manually call memlet propagation here to ensure that all subsets are properly updated.
        # This can solve issues when, e.g., applying MapFission through `SDFG.apply_transformations_repeated`.
        propagate_memlets_state(sdfg, graph)
