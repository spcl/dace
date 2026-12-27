# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import ast
import copy
import sys
import time
from collections import defaultdict

import networkx as nx

import dace
from dace import data, subsets, symbolic, utils
from dace.frontend.python import astutils
from dace.memlet import Memlet
from dace.properties import CodeBlock
from dace.sdfg import dealias, scope
from dace.sdfg import graph as gr
from dace.sdfg import nodes as nd
from dace.sdfg import utils as sdutil
from dace.sdfg.analysis import cfg as cfg_analysis
from dace.sdfg.analysis.schedule_tree import passes as stpasses
from dace.sdfg.analysis.schedule_tree import treenodes as tn
from dace.sdfg.memlet_utils import MemletReplacer
from dace.sdfg.propagation import align_memlet
from dace.sdfg.sdfg import SDFG, InterstateEdge
from dace.sdfg.state import (
    BreakBlock,
    ConditionalBlock,
    ContinueBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    FunctionCallRegion,
    LoopRegion,
    NamedRegion,
    ReturnBlock,
    SDFGState,
    UnstructuredControlFlow,
)
from dace.transformation.passes.analysis import StateReachability
from dace.transformation.passes.simplification.control_flow_raising import negates_conditions

NODE_TO_SCOPE_TYPE = {
    dace.nodes.MapEntry: tn.MapScope,
    dace.nodes.ConsumeEntry: tn.ConsumeScope,
}


class _InterstateMemletReplacer(MemletReplacer):
    """
    Rewrites reads of nested-SDFG data containers inside inter-state edge code (conditions and assignment values)
    to the corresponding accesses of the parent SDFG, as given by the memlets connected to the nested SDFG node.

    A connector describes the container it is connected to, so its accesses keep their subsets: subscripts
    (``A[2]``) and bare scalar reads (``s``) are renamed to the external container (e.g., ``B[2]`` or ``c[0]``).
    A bare reference to a non-scalar container (e.g., in ``A is not None``) is renamed as-is.
    """

    def __init__(self, arrays: dict[str, data.Data], mapping: dict[str, Memlet]) -> None:
        """
        :param arrays: The nested SDFG's data descriptors.
        :param mapping: A mapping from nested container names to the external memlets they are connected to.
        """
        super().__init__(arrays, self._rename_memlet, set(mapping.keys()) & set(arrays.keys()))
        self.mapping = mapping
        self.replace_count = 0

    def _rename_memlet(self, memlet: Memlet) -> Memlet:
        self.replace_count += 1
        result = copy.deepcopy(memlet)
        result.data = self.mapping[memlet.data].data
        return result

    def _rename(self, node: ast.Name) -> ast.Name:
        self.replace_count += 1
        return ast.copy_location(ast.Name(id=self.mapping[node.id].data, ctx=node.ctx), node)

    def visit_Name(self, node: ast.Name):
        if node.id not in self.array_filter:
            return node
        if isinstance(self.arrays[node.id], data.Scalar):
            return self._replace(node)
        return self._rename(node)

    def visit_Compare(self, node: ast.Compare):
        # ``arr is [not] None`` refers to the container itself and must keep a bare name
        if (
            len(node.ops) == 1
            and isinstance(node.ops[0], (ast.Is, ast.IsNot))
            and len(node.comparators) == 1
            and isinstance(node.comparators[0], ast.Constant)
            and node.comparators[0].value is None
            and isinstance(node.left, ast.Name)
        ):
            if node.left.id in self.array_filter:
                node.left = self._rename(node.left)
            return node
        return self.generic_visit(node)


def _replace_interstate_edge_reads(sdfg: SDFG, mapping: dict[str, Memlet]) -> None:
    """
    Replaces all reads of the given data containers in the inter-state edges of an SDFG with the corresponding
    accesses to the external memlets (see ``_InterstateMemletReplacer``).

    :param sdfg: The (nested) SDFG whose inter-state edges are rewritten in-place.
    :param mapping: A mapping from internal data container names to external memlets.
    """
    if not mapping:
        return
    for e in sdfg.all_interstate_edges():
        for k, v in e.data.assignments.items():
            replacer = _InterstateMemletReplacer(sdfg.arrays, mapping)
            vast = replacer.visit(ast.parse(v))
            if replacer.replace_count > 0:
                e.data.assignments[k] = astutils.unparse(vast)
        replacer = _InterstateMemletReplacer(sdfg.arrays, mapping)
        cond = replacer.visit(ast.parse(e.data.condition.as_string))
        if replacer.replace_count > 0:
            e.data.condition.as_string = astutils.unparse(cond)
            e.data._uncond = None
            e.data._cond_sympy = None


def normalize_memlet(sdfg: SDFG, state: SDFGState, original: gr.MultiConnectorEdge[Memlet], data: str) -> Memlet:
    """
    Normalizes a memlet to a given data descriptor.

    :param sdfg: The SDFG.
    :param state: The state.
    :param original: The original memlet.
    :param data: The data descriptor.
    :return: A new memlet.
    """
    # Shallow copy edge
    edge = gr.MultiConnectorEdge(
        original.src, original.src_conn, original.dst, original.dst_conn, copy.deepcopy(original.data), original.key
    )
    edge.data.try_initialize(sdfg, state, edge)

    if "." in edge.data.data and edge.data.data.startswith(data + "."):
        return edge.data
    if edge.data.data == data:
        return edge.data

    memlet = edge.data
    if memlet._is_data_src:
        new_subset, new_osubset = memlet.get_dst_subset(edge, state), memlet.get_src_subset(edge, state)
    else:
        new_subset, new_osubset = memlet.get_src_subset(edge, state), memlet.get_dst_subset(edge, state)

    memlet.data = data
    memlet.subset = new_subset
    memlet.other_subset = new_osubset
    memlet._is_data_src = True
    return memlet


def _replace_memlets(sdfg: SDFG, input_mapping: dict[str, Memlet], output_mapping: dict[str, Memlet]):
    """
    Replaces all uses of data containers in memlets and interstate edges in an SDFG.

    :param sdfg: The SDFG.
    :param input_mapping: A mapping from internal data descriptor names to external input memlets.
    :param output_mapping: A mapping from internal data descriptor names to external output memlets.
    """
    for state in sdfg.states():
        for e in state.edges():
            mpath = state.memlet_path(e)
            src = mpath[0].src
            dst = mpath[-1].dst
            memlet = e.data
            if memlet.data is None:
                continue
            if isinstance(src, dace.nodes.AccessNode) and src.data in input_mapping:
                src_data = src.data
                src_memlet = align_memlet(state, e, False)
                src_memlet.data = input_mapping[src.data].data
            else:
                src_data = None
                src_memlet = None
            if isinstance(dst, dace.nodes.AccessNode) and dst.data in output_mapping:
                dst_data = dst.data
                dst_memlet = align_memlet(state, e, True)
                dst_memlet.data = output_mapping[dst.data].data
            else:
                dst_data = None
                dst_memlet = None

            # Neither end is a mapped container
            if src_data is None and dst_data is None:
                if e.data.data in input_mapping or e.data.data in output_mapping:
                    mapping = input_mapping if e.data.data in input_mapping else output_mapping
                    # ``dst`` is where the container sits on this edge, not which connector list names it
                    aligns_to_dst = not (
                        isinstance(mpath[0].src, dace.nodes.AccessNode) and mpath[0].src.data == e.data.data
                    )
                    memlet = align_memlet(state, e, aligns_to_dst)
                    memlet.data = mapping[e.data.data].data
                e.data = memlet
            else:
                if src_memlet is not None:
                    memlet.src_subset = src_memlet.subset
                if dst_memlet is not None:
                    memlet.dst_subset = dst_memlet.subset
                if memlet.data == src_data:
                    memlet.data = src_memlet.data
                elif memlet.data == dst_data:
                    memlet.data = dst_memlet.data

    # If a container name is both in the input connectors and output connectors with different memlets, this is
    # undefined behavior. Prefer output.
    _replace_interstate_edge_reads(sdfg, {**input_mapping, **output_mapping})


def _remove_name_collisions(sdfg: SDFG) -> None:
    """
    Removes name collisions in nested SDFGs by renaming states, data containers, and symbols.

    This function works in-place on the given SDFG.

    :param sdfg: The SDFG to operate on.
    """
    state_names_seen = set()
    identifiers_seen = set()

    for nsdfg in sdfg.all_sdfgs_recursive():
        # Rename duplicate states and control flow blocks, whose labels are targets of gotos
        for block in nsdfg.all_control_flow_blocks():
            if block is nsdfg:
                continue
            if block.label in state_names_seen:
                block.label = utils.find_new_name(block.label, state_names_seen)
            state_names_seen.add(block.label)

        replacements: dict[str, str] = {}
        parent_node = nsdfg.parent_nsdfg_node

        # Preserve top-level SDFG names
        do_not_replace = False
        if not parent_node:
            do_not_replace = True

        # Avoid every name the SDFG holds, not only those seen so far
        taken_names = set(identifiers_seen)
        taken_names |= set(nsdfg.arrays.keys())
        taken_names |= set(nsdfg.get_all_toplevel_symbols())
        taken_names |= set(nsdfg.constants_prop.keys())

        def _mint(name: str) -> str:
            new_name = utils.find_new_name(name, taken_names)
            taken_names.add(new_name)
            replacements[name] = new_name
            return new_name

        # Rename duplicate data containers
        for name, desc in nsdfg.arrays.items():
            if name in identifiers_seen:
                if not desc.transient or do_not_replace:
                    continue

                name = _mint(name)
            identifiers_seen.add(name)

        # Rename duplicate top-level symbols
        for name in nsdfg.get_all_toplevel_symbols():
            # Will already be renamed during conversion
            if parent_node is not None and name in parent_node.symbol_mapping:
                continue

            if name in identifiers_seen and not do_not_replace:
                name = _mint(name)
            identifiers_seen.add(name)

        # Rename duplicate constants
        for name in nsdfg.constants_prop.keys():
            if name in identifiers_seen and not do_not_replace:
                name = _mint(name)
            identifiers_seen.add(name)

        # If there is a name collision, replace all uses of the old names with the new names
        if replacements:
            nsdfg.replace_dict(replacements)


def _make_view_node(
    state: SDFGState, edge: gr.MultiConnectorEdge[Memlet], view_name: str, viewed_name: str
) -> tn.ViewNode:
    """
    Helper function to create a view schedule tree node from a memlet edge.
    """
    sdfg = state.parent
    normalized = normalize_memlet(sdfg, state, edge, viewed_name)
    view_node = tn.ViewNode(
        target=view_name,
        source=viewed_name,
        memlet=normalized,
        src_desc=sdfg.arrays[viewed_name],
        view_desc=sdfg.arrays[view_name],
    )
    return view_node


def _replace_symbols_until_set(nsdfg: dace.nodes.NestedSDFG) -> None:
    """
    Replaces symbol values in a nested SDFG until their value has been reset. This is used for matching symbol
    namespaces between an SDFG and a nested SDFG.
    """
    mapping = nsdfg.symbol_mapping
    sdfg = nsdfg.sdfg
    reachable_states = StateReachability().apply_pass(sdfg, {})[sdfg.cfg_id]
    redefined_symbols: dict[SDFGState, set[str]] = defaultdict(set)

    # Collect redefined symbols
    for e in sdfg.edges():
        redefined = e.data.assignments.keys()
        redefined_symbols[e.dst] |= redefined
        for reachable in reachable_states[e.dst]:
            redefined_symbols[reachable] |= redefined

    # Replace everything but the redefined symbols
    for state in sdfg.nodes():
        per_state_mapping = {k: v for k, v in mapping.items() if k not in redefined_symbols[state]}
        symbolic.safe_replace(per_state_mapping, state.replace_dict)
        for e in sdfg.out_edges(state):
            symbolic.safe_replace(per_state_mapping, lambda d: e.data.replace_dict(d, replace_keys=False))


def _prepare_schedule_tree_edges(
    state: SDFGState,
) -> tuple[
    dict[gr.MultiConnectorEdge[Memlet], tn.ScheduleTreeNode], dict[nd.EntryNode, list[gr.MultiConnectorEdge[Memlet]]]
]:
    """
    Creates a dictionary mapping edges to their corresponding schedule tree nodes, if relevant.
    This handles view edges, reference sets, and dynamic map inputs.

    :param state: The state.
    """
    result: dict[gr.MultiConnectorEdge[Memlet], tn.ScheduleTreeNode] = {}
    scope_to_edges: dict[nd.EntryNode, list[gr.MultiConnectorEdge[Memlet]]] = defaultdict(list)
    edges_to_ignore = set()
    sdfg = state.parent

    for edge in state.edges():
        if edge in edges_to_ignore or edge in result:
            continue
        if edge.data.is_empty():  # Ignore empty memlets
            edges_to_ignore.add(edge)
            continue

        # Part of a memlet path - only consider innermost memlets
        mtree = state.memlet_tree(edge)
        all_edges = set(mtree)
        leaves = set(mtree.leaves())
        edges_to_ignore.update(all_edges - leaves)

        # For every tree leaf, create a copy/view/reference set node as necessary
        for e in leaves:
            if e in edges_to_ignore or e in result:
                continue

            # 1. Check for views
            if isinstance(e.src, dace.nodes.AccessNode):
                desc = e.src.desc(sdfg)
                if isinstance(desc, dace.data.View):
                    vedge = sdutil.get_view_edge(state, e.src)
                    if e is vedge:
                        viewed_node = sdutil.get_view_node(state, e.src)
                        result[e] = _make_view_node(state, e, e.src.data, viewed_node.data)
                        scope = state.entry_node(e.dst if mtree.downwards else e.src)
                        scope_to_edges[scope].append(e)
                        continue
            if isinstance(e.dst, dace.nodes.AccessNode):
                desc = e.dst.desc(sdfg)
                if isinstance(desc, dace.data.View):
                    vedge = sdutil.get_view_edge(state, e.dst)
                    if e is vedge:
                        viewed_node = sdutil.get_view_node(state, e.dst)
                        result[e] = _make_view_node(state, e, e.dst.data, viewed_node.data)
                        scope = state.entry_node(e.dst if mtree.downwards else e.src)
                        scope_to_edges[scope].append(e)
                        continue

            # 2. Check for reference sets
            if isinstance(e.dst, dace.nodes.AccessNode) and e.dst_conn == "set":
                assert isinstance(e.dst.desc(sdfg), dace.data.Reference)

                # Determine source
                if isinstance(mtree.root().edge.src, dace.nodes.CodeNode):
                    src_desc = mtree.root().edge.src
                else:
                    src_desc = sdfg.arrays[e.data.data]
                result[e] = tn.RefSetNode(
                    target=e.dst.data, memlet=e.data, src_desc=src_desc, ref_desc=sdfg.arrays[e.dst.data]
                )
                scope = state.entry_node(e.dst if mtree.downwards else e.src)
                scope_to_edges[scope].append(e)
                continue

            # 3. Check for copies
            # Get both ends of the memlet path
            mpath = state.memlet_path(e)
            src = mpath[0].src
            dst = mpath[-1].dst
            if not isinstance(src, dace.nodes.AccessNode):
                continue
            if not isinstance(dst, (dace.nodes.AccessNode, dace.nodes.EntryNode)):
                continue

            if isinstance(dst, dace.nodes.EntryNode):
                # Special case: dynamic map range has no data
                result[e] = tn.DynScopeCopyNode(target=e.dst_conn, memlet=e.data)
            else:
                # A copy writes the destination container and reads the source container of the whole path. The memlet
                # is normalized to the source, with ``other_subset`` as the destination subset. This does not depend on
                # whether the copy goes into a scope, out of a scope, or stays in the same scope.
                new_memlet = normalize_memlet(sdfg, state, e, src.data)
                if new_memlet._is_data_src is False and new_memlet.data == src.data == dst.data:
                    # ``normalize_memlet`` keeps a copy within one container as is if its memlet is written on the
                    # destination side. Turn it around, so that ``memlet.subset`` is the subset that is read
                    read_subset = new_memlet.src_subset
                    if read_subset is None:
                        read_subset = subsets.Range.from_array(sdfg.arrays[src.data])
                    new_memlet.subset, new_memlet.other_subset = read_subset, new_memlet.dst_subset
                    new_memlet._is_data_src = True
                result[e] = tn.CopyNode(target=dst.data, memlet=new_memlet)

            scope = state.entry_node(e.dst if mtree.downwards else e.src)
            scope_to_edges[scope].append(e)

    return result, scope_to_edges


def _find_allocations(
    sdfg: SDFG, in_dataflow_scope: bool = False, allocations: dict[int, list[str]] | None = None
) -> dict[int, list[str]]:
    """
    Finds the transients of an SDFG, and of all SDFGs nested in it, that are allocated in a dataflow scope or a control
    flow region. These are the transients of nested SDFGs that run in a dataflow scope, transients that are only accessed
    within one scope, and transients with a ``Region`` lifetime.

    :param sdfg: The SDFG to search.
    :param in_dataflow_scope: Whether the SDFG itself runs in a dataflow scope.
    :param allocations: The result of the calling function, which is extended.
    :return: The names of the transients by the ID of the nested SDFG, scope entry node, or region that allocates them.
    """
    allocations = allocations if allocations is not None else {}

    def is_allocated_locally(name: str) -> bool:
        desc = sdfg.arrays[name]
        return desc.transient and not isinstance(desc, (data.View, data.Reference)) and not desc.lifetime.outlives_sdfg

    # As in code generation, transients of a single state are allocated in the innermost scope around all accesses
    scope_of: dict[str, nd.EntryNode | None] = {}
    states_of: dict[str, list[SDFGState]] = defaultdict(list)
    shared = set(sdfg.shared_transients(check_toplevel=False))
    for state in sdfg.states():
        parents = state.scope_dict()
        for node in state.nodes():
            if isinstance(node, nd.AccessNode):
                name = node.root_data
                if not states_of[name] or states_of[name][-1] is not state:
                    states_of[name].append(state)
                if name in scope_of:
                    in_scope = parents[node] is not None and scope_of[name] is not None
                    scope_of[name] = (
                        scope.common_parent_scope(parents, parents[node], scope_of[name])
                        if in_scope and name not in shared
                        else None
                    )
                else:
                    scope_of[name] = parents[node] if name not in shared else None
            elif isinstance(node, nd.NestedSDFG):
                _find_allocations(node.sdfg, in_dataflow_scope or parents[node] is not None, allocations)

    for name, entry in scope_of.items():
        if not is_allocated_locally(name):
            continue
        lifetime = sdfg.arrays[name].lifetime
        if lifetime.is_region:
            blocks = cfg_analysis.blocks_around(states_of[name])
            level = scope.nesting_level(lifetime.levels_up, len(blocks) + 1)
            if level < len(blocks):
                region = blocks[level]
                if isinstance(region, ConditionalBlock):
                    region = states_of[name][0].parent_graph
                    while region.parent_graph is not blocks[level]:
                        region = region.parent_graph
                allocations.setdefault(id(region), []).append(name)
                continue
        if entry is not None and lifetime.is_automatic:
            allocations.setdefault(id(entry), []).append(name)
        elif in_dataflow_scope:
            allocations.setdefault(id(sdfg.parent_nsdfg_node), []).append(name)

    return allocations


def _state_schedule_tree(state: SDFGState, allocations: dict[int, list[str]]) -> list[tn.ScheduleTreeNode]:
    """
    Use scope-aware topological sort to get nodes by scope and return the schedule tree of this state.

    :param state: The state.
    :param allocations: Transients to allocate in nested SDFGs and scopes (see :func:`_find_allocations`).
    :return: A list of schedule tree nodes for the whole state.
    """
    result: list[tn.ScheduleTreeNode] = []
    sdfg = state.parent

    edge_to_stree: dict[gr.MultiConnectorEdge[Memlet], tn.ScheduleTreeNode]
    scope_to_edges: dict[nd.EntryNode, list[gr.MultiConnectorEdge[Memlet]]]
    edge_to_stree, scope_to_edges = _prepare_schedule_tree_edges(state)
    edges_to_ignore = set()

    # Handle all unscoped edges to generate output views
    views = _generate_views_in_scope(scope_to_edges[None], edge_to_stree)
    result.extend(views)

    scopes: list[list[tn.ScheduleTreeNode]] = []
    for node in sdutil.scope_aware_topological_sort(state):
        if isinstance(node, dace.nodes.EntryNode):
            # Handle dynamic scope inputs
            for e in state.in_edges(node):
                if e in edges_to_ignore:
                    continue
                if e in edge_to_stree:
                    result.append(edge_to_stree[e])
                    edges_to_ignore.add(e)
                elif isinstance(node, dace.nodes.ConsumeEntry) and e.dst_conn == "IN_stream":
                    # The consumed stream is read through the scope, so its edge is not a memlet tree leaf
                    result.append(tn.DynScopeCopyNode(target="IN_stream", memlet=copy.deepcopy(e.data)))
                    edges_to_ignore.add(e)

            # Handle all scoped edges to generate (views)
            views = _generate_views_in_scope(scope_to_edges[node], edge_to_stree)
            result.extend(views)

            # Create scope node and add to stack
            scopes.append(result)
            subnodes = [tn.AllocNode(target=name) for name in allocations.get(id(node), [])]
            scope_node: tn.DataflowScope = NODE_TO_SCOPE_TYPE[type(node)](state=state, node=node, children=subnodes)
            result.append(scope_node)
            result = subnodes
        elif isinstance(node, dace.nodes.ExitNode):
            result = scopes.pop()
            parent = result[-1]
            assert isinstance(parent, tn.ScheduleTreeScope)
            for child in parent.children:
                child.parent = parent
        elif isinstance(node, dace.nodes.NestedSDFG):
            nested_array_mapping_input = {}
            nested_array_mapping_output = {}

            # Replace symbols and memlets in nested SDFGs to match the namespace of the parent SDFG
            _replace_symbols_until_set(node)

            for e in state.all_edges(node):
                conn = e.dst_conn if e.dst is node else e.src_conn
                if e.data.is_empty() or not conn:
                    continue
                if e.dst is node:
                    nested_array_mapping_input[conn] = e.data
                else:
                    nested_array_mapping_output[conn] = e.data

            _replace_memlets(node.sdfg, nested_array_mapping_input, nested_array_mapping_output)

            # Insert the nested SDFG flattened
            nested_stree = _nested_schedule_tree(node.sdfg, allocations)
            _bind_exits_to_label(nested_stree, state, node)
            result.extend(tn.AllocNode(target=name) for name in allocations.get(id(node), []))
            result.extend(nested_stree.children)

        elif isinstance(node, dace.nodes.Tasklet):
            in_memlets = {e.dst_conn: e.data for e in state.in_edges(node) if e.dst_conn}
            out_memlets = {e.src_conn: e.data for e in state.out_edges(node) if e.src_conn}
            tasklet_node = tn.TaskletNode(node=node, in_memlets=in_memlets, out_memlets=out_memlets)
            result.append(tasklet_node)
        elif isinstance(node, dace.nodes.LibraryNode):
            # NOTE: LibraryNodes do not necessarily have connectors. Empty (dependency) memlets are implied by the
            # order of the schedule tree and are not part of the memlet sets.
            if node.in_connectors:
                in_memlets = {e.dst_conn: e.data for e in state.in_edges(node) if e.dst_conn}
            else:
                in_memlets = {e.data for e in state.in_edges(node) if not e.data.is_empty()}
            if node.out_connectors:
                out_memlets = {e.src_conn: e.data for e in state.out_edges(node) if e.src_conn}
            else:
                out_memlets = {e.data for e in state.out_edges(node) if not e.data.is_empty()}
            libnode = tn.LibraryCall(node=node, in_memlets=in_memlets, out_memlets=out_memlets)
            result.append(libnode)
        elif isinstance(node, dace.nodes.AccessNode):
            # If one of the neighboring edges has a schedule tree node attached to it, use that
            # (except for views, which were generated above)
            for e in state.all_edges(node):
                if e in edges_to_ignore:
                    continue
                if e in edge_to_stree:
                    if isinstance(edge_to_stree[e], tn.ViewNode):
                        continue
                    result.append(edge_to_stree[e])
                    edges_to_ignore.add(e)

    assert len(scopes) == 0

    return result


def _nested_sdfg_return_label(state: SDFGState, node: nd.NestedSDFG) -> str:
    """
    Returns a unique label name for the end of a flattened nested SDFG.

    :param state: The state containing the nested SDFG node.
    :param node: The nested SDFG node.
    :return: A label name that does not clash with any control flow block label in the SDFG tree.
    """
    existing = {block.label for block in state.sdfg.root_sdfg.all_control_flow_blocks(recursive=True)}
    return utils.find_new_name(f"__return_{state.label}_{state.node_id(node)}", existing)


def _bind_exits_to_label(scope: tn.ScheduleTreeScope, state: SDFGState, node: nd.NestedSDFG) -> None:
    """
    Rewrites the exit gotos of a flattened nested SDFG to jump to a label at its end instead.

    Exiting a nested SDFG (e.g., through a return block) only exits the nested SDFG, not the SDFG it is contained in.
    Since exit gotos of nested SDFGs within this one were already bound to their own labels, all remaining exit gotos
    belong to this nested SDFG.

    :param scope: The schedule tree of the nested SDFG, which is modified in-place.
    :param state: The state containing the nested SDFG node.
    :param node: The nested SDFG node.
    """
    exits = [n for n in scope.preorder_traversal() if isinstance(n, tn.GotoNode) and n.target is None]
    if not exits:
        return
    label = _nested_sdfg_return_label(state, node)
    for goto in exits:
        goto.target = label
    scope.add_child(tn.StateLabel(state=label))


def _general_block_end_label(region: ControlFlowRegion) -> str:
    """
    Returns a unique label name for the end of a region that is converted to a general block.

    The label is named after the start block of the region, since block labels are unique in the SDFG tree, whereas
    several nested SDFGs can have the same name.

    :param region: The region.
    :return: A label name that does not clash with any control flow block label in the SDFG tree.
    """
    existing = {block.label for block in region.sdfg.root_sdfg.all_control_flow_blocks(recursive=True)}
    return utils.find_new_name(f"__end_{region.start_block.label}", existing)


def _always_takes_an_edge(edges: list[gr.Edge[InterstateEdge]]) -> bool:
    """
    Whether one of the given outgoing edges of a block is always taken: one is unconditional, or the condition of the
    last one is the negation of all others.

    :param edges: All outgoing edges of a block.
    :return: True if an edge is always taken, False if the region may end after the block.
    """
    if any(edge.data.is_unconditional() for edge in edges):
        return True
    conditions = [edge.data.condition_sympy() for edge in edges]
    return len(conditions) > 1 and negates_conditions(conditions[-1], conditions[:-1])


def _edge_assignments(edge: gr.Edge[InterstateEdge]) -> list[tn.ScheduleTreeNode]:
    """Returns one assignment node for each symbol that an interstate edge assigns."""
    return [tn.AssignNode(name=aname, value=CodeBlock(aval)) for aname, aval in edge.data.assignments.items()]


def _isedge_schedule_tree(edge: gr.Edge[InterstateEdge]) -> list[tn.ScheduleTreeNode]:
    """
    Converts an interstate edge in unstructured control flow to assignments and a jump to its destination.

    The assignments of a conditional edge only apply if the edge is taken, and its condition uses the values from before
    the assignments. Both are therefore nested in the conditional scope.

    :param edge: The interstate edge.
    :return: A list of schedule tree nodes.
    """
    result = _edge_assignments(edge) + [tn.GotoNode(target=edge.dst.label)]
    if edge.data.is_unconditional():
        return result
    return [tn.StateIfScope(condition=edge.data.condition, children=result)]


def _structured_schedule_tree(
    region: ControlFlowRegion, allocations: dict[int, list[str]]
) -> list[tn.ScheduleTreeNode]:
    """
    Converts a region in which every block has at most one outgoing edge to a sequence of nodes.

    If the condition of an edge does not hold, the region ends (but, e.g., an enclosing loop continues with the next
    iteration). The assignments of the edge and all subsequent blocks are therefore nested in a conditional scope.

    :param region: The region to convert.
    :param allocations: Transients to allocate in nested SDFGs and scopes (see :func:`_find_allocations`).
    :return: A list of schedule tree nodes.
    """
    chain: list[tuple[ControlFlowBlock, gr.Edge[InterstateEdge] | None]] = []
    block = region.start_block
    while block is not None:
        edge = next(iter(region.out_edges(block)), None)
        chain.append((block, edge))
        block = edge.dst if edge is not None else None

    # Create the nodes back to front, as scopes are created with their contents
    result: list[tn.ScheduleTreeNode] = []
    for block, edge in reversed(chain):
        if edge is not None:
            result = _edge_assignments(edge) + result
            if not edge.data.is_unconditional():
                result = [tn.IfScope(condition=edge.data.condition, children=result)]
        result = _block_schedule_tree(block, allocations) + result
    return result


def _block_schedule_tree(block: ControlFlowBlock, allocations: dict[int, list[str]]) -> list[tn.ScheduleTreeNode]:
    if isinstance(block, ControlFlowRegion):
        children: list[tn.ScheduleTreeNode] = []

        if isinstance(block, UnstructuredControlFlow) or any(block.out_degree(n) > 1 for n in block.nodes()):
            # This control flow graph contains multiple outgoing edges from a single node, which indicates
            # unstructured control flow. This is represented through a GBlock that wraps everything. Every block
            # starts with a label, followed by its contents and the gotos of its outgoing edges. The start block comes
            # first. If no outgoing edge is taken, the region ends, so all blocks but the last one jump to a label at
            # the end instead of falling through to the next block. The jump is omitted if it is unreachable, as the
            # additional edge would keep loops from being detected after a conversion back to an SDFG.
            subnodes: list[tn.ScheduleTreeNode] = []
            start_block = block.start_block
            blocks = [start_block] + [n for n in block.nodes() if n is not start_block]
            end_label = _general_block_end_label(block)
            for n in blocks:
                subnodes.append(tn.StateLabel(state=n))
                subnodes.extend(_block_schedule_tree(n, allocations))
                oedges = block.out_edges(n)
                # Conditional transitions come first, such that an unconditional transition does not shadow them
                for oe in sorted(oedges, key=lambda e: e.data.is_unconditional()):
                    subnodes.extend(_isedge_schedule_tree(oe))
                if n is not blocks[-1] and not _always_takes_an_edge(oedges):
                    subnodes.append(tn.GotoNode(target=end_label))
            subnodes.append(tn.StateLabel(state=end_label))  # Removed below if it is unused
            gblock = tn.GBlock(children=subnodes)
            children = [gblock]
        else:
            # No unstructured control flow present - traverse in a linear fashion.
            children = _structured_schedule_tree(block, allocations)

        children = [tn.AllocNode(target=name) for name in allocations.get(id(block), [])] + children

        # Function call regions derive from named regions, but are flattened like any other region
        if isinstance(block, NamedRegion) and not isinstance(block, FunctionCallRegion):
            return [tn.NamedRegionScope(label=block.label, children=children)]

        if isinstance(block, LoopRegion):
            # If this is a loop region, wrap everything in a loop scope node.
            variant = tn.loop_variant(block)
            if variant == "for":
                return [tn.ForScope(loop=block, children=children)]

            if variant == "while":
                return [tn.WhileScope(loop=block, children=children)]

            if variant == "do-while":
                return [tn.DoWhileScope(loop=block, children=children)]

            # If we end up here, we don't need more granularity and just use a general loop scope.
            return [tn.LoopScope(loop=block, children=children)]

        return children

    if isinstance(block, ConditionalBlock):
        result: list[tn.ScheduleTreeNode] = []
        if_node = tn.IfScope(
            condition=block.branches[0][0], children=_block_schedule_tree(block.branches[0][1], allocations)
        )
        result.append(if_node)
        for cond, branch_body in block.branches[1:]:
            if cond is not None:
                elif_node = tn.ElifScope(condition=cond, children=_block_schedule_tree(branch_body, allocations))
                result.append(elif_node)
            else:
                else_node = tn.ElseScope(children=_block_schedule_tree(branch_body, allocations))
                result.append(else_node)
        return result

    if isinstance(block, SDFGState):
        return _state_schedule_tree(block, allocations)

    if isinstance(block, BreakBlock):
        return [tn.BreakNode()]

    if isinstance(block, ContinueBlock):
        return [tn.ContinueNode()]

    if isinstance(block, ReturnBlock):
        # For return blocks, add a goto node to the end of the schedule tree.
        # NOTE: Return blocks currently always exit the entire SDFG context they are contained in, meaning that the exit
        # goto has target=None. However, in the future we want to adapt Return blocks to be able to return only a
        # function region, if contained inside of one - in which case the target will need to be changed to NOT exit the
        # entire SDFG.
        goto_node = tn.GotoNode(target=None)
        return [goto_node]

    raise tn.UnsupportedScopeException(type(block).__name__)


def _generate_views_in_scope(
    edges: list[gr.MultiConnectorEdge[Memlet]], edge_to_stree: dict[gr.MultiConnectorEdge[Memlet], tn.ScheduleTreeNode]
) -> list[tn.ScheduleTreeNode]:
    """
    Generates all view and reference set edges in the correct order. This function is intended to be used
    at the beginning of a scope.
    """
    result: list[tn.ScheduleTreeNode] = []

    # Make a dependency graph of all the views
    g = nx.DiGraph()
    node_to_stree = {}
    for e in edges:
        if e not in edge_to_stree:
            continue
        st = edge_to_stree[e]
        if not isinstance(st, tn.ViewNode):
            continue
        g.add_edge(st.source, st.target)
        node_to_stree[st.target] = st

    # Traverse in order and deduplicate
    already_generated = set()
    for n in nx.topological_sort(g):
        if n in node_to_stree and n not in already_generated:
            result.append(node_to_stree[n])
            already_generated.add(n)

    return result


def _prepare_sdfg_for_conversion(sdfg: SDFG, *, toplevel: bool) -> None:
    from dace.transformation import helpers as xfh  # Avoid import loop

    # Split edges with assignments and conditions
    xfh.split_interstate_edges(sdfg)

    if toplevel:  # Top-level SDFG preparation (only perform once)
        # Handle name collisions (in arrays, state labels, symbols)
        _remove_name_collisions(sdfg)

        # Ensure no arrays alias in SDFG tree
        dealias.dealias_sdfg_recursive(sdfg)


def _create_unified_descriptor_repository(sdfg: SDFG, stree: tn.ScheduleTreeRoot) -> None:
    """
    Creates a single descriptor repository from an SDFG and all nested SDFGs. This includes
    data containers, symbols, constants, etc.

    :param sdfg: The top-level SDFG to create the repository from.
    :param stree: The tree root in which to make the unified descriptor repository.
    """
    stree.containers = sdfg.arrays
    stree.symbols = sdfg.symbols
    stree.constants = sdfg.constants_prop
    stree.callback_mapping = dict(sdfg.callback_mapping)
    stree.arg_names = list(sdfg.arg_names)

    # Since the SDFG is assumed to be de-aliased and contain unique names, we union the contents of
    # the nested SDFGs' descriptor repositories
    for nsdfg in sdfg.all_sdfgs_recursive():
        transients = {k: v for k, v in nsdfg.arrays.items() if v.transient}
        symbols = {k: v for k, v in nsdfg.symbols.items() if k not in stree.symbols}
        constants = {k: v for k, v in nsdfg.constants_prop.items() if k not in stree.constants}
        stree.containers.update(transients)
        stree.symbols.update(symbols)
        stree.constants.update(constants)
        for name, callback in nsdfg.callback_mapping.items():
            stree.callback_mapping.setdefault(name, callback)

        # Code blocks of all SDFGs are merged per code generation target, without duplicates
        for merged, code in (
            (stree.global_code, nsdfg.global_code),
            (stree.init_code, nsdfg.init_code),
            (stree.exit_code, nsdfg.exit_code),
        ):
            for target, block in code.items():
                if target not in merged:
                    merged[target] = CodeBlock(block.as_string, block.language)
                elif block.as_string.strip() and block.as_string not in merged[target].as_string:
                    merged[target] = CodeBlock(merged[target].as_string + "\n" + block.as_string, block.language)


def _nested_schedule_tree(sdfg: SDFG, allocations: dict[int, list[str]]) -> tn.ScheduleTreeScope:
    """
    Converts a nested SDFG into a scope that holds its contents. The nested SDFG is modified in-place.

    :param sdfg: The nested SDFG, whose names were already made unique in the top-level SDFG.
    :param allocations: Transients to allocate in nested SDFGs and scopes (see :func:`_find_allocations`).
    :return: A scope with the contents of the nested SDFG.
    """
    _prepare_sdfg_for_conversion(sdfg, toplevel=False)
    return _finalize_tree(tn.ScheduleTreeScope(children=_block_schedule_tree(sdfg, allocations)), toplevel=False)


def _finalize_tree(tree: tn.ScheduleTreeScope, *, toplevel: bool) -> tn.ScheduleTreeScope:
    """Validates and cleans up a newly created (part of a) schedule tree."""
    tn.validate_has_no_other_node_types(tree)
    tn.validate_children_and_parents_align(tree, root=toplevel)
    stpasses.remove_unused_and_duplicate_labels(tree)
    return tree


def as_schedule_tree(sdfg: SDFG, *, in_place: bool = False) -> tn.ScheduleTreeRoot:
    """
    Converts an SDFG into a schedule tree. The schedule tree is a tree of nodes that represent the execution order of
    the SDFG.
    Each node in the tree can either represent a single statement (symbol assignment, tasklet, copy, library node, etc.)
    or a ``ScheduleTreeScope`` block (map, for-loop, etc.) that contains other nodes.

    It can be used to generate code from an SDFG, or to perform schedule transformations on the SDFG. For example,
    erasing an empty if branch, or merging two consecutive for-loops. The SDFG can then be reconstructed via the
    ``from_schedule_tree`` function.

    :param sdfg: The SDFG to convert.
    :param in_place: If True, the SDFG is modified in-place. Otherwise, a copy is made. Note that the SDFG might not be
                     usable after the conversion if ``in_place`` is True!
    :return: A schedule tree representing the given SDFG.
    """

    if not in_place:
        sdfg = copy.deepcopy(sdfg)

    _prepare_sdfg_for_conversion(sdfg, toplevel=True)

    result = tn.ScheduleTreeRoot(name=sdfg.name, children=[])
    _create_unified_descriptor_repository(sdfg, result)
    result.add_children(_block_schedule_tree(sdfg, _find_allocations(sdfg)))

    return _finalize_tree(result, toplevel=True)


if __name__ == "__main__":
    s = time.time()
    sdfg = SDFG.from_file(sys.argv[1])
    print("Loaded SDFG in", time.time() - s, "seconds")
    s = time.time()
    stree = as_schedule_tree(sdfg, in_place=True)
    print("Created schedule tree in", time.time() - s, "seconds")

    with open("output_stree.txt", "w") as fp:
        fp.write(stree.as_string(-1) + "\n")
