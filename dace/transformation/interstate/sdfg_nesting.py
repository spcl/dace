# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""SDFG nesting transformation."""

import copy
import itertools
import operator
import warnings
from copy import deepcopy as dc
from functools import reduce

import networkx as nx
from dace.properties import CodeBlock, Property, make_properties
from dace.sdfg.graph import MultiConnectorEdge, SubgraphView

from dace import Memlet, data, dtypes, memlet, symbolic
from dace.properties import Property, make_properties
from dace.sdfg import SDFG, SDFGState, dealias, nodes, propagation, utils
from dace.sdfg import utils as sdutil
from dace.sdfg.state import LoopRegion
from dace.transformation import helpers, transformation


def _is_view_of(state: SDFGState, node: nodes.Node, viewed: nodes.AccessNode) -> bool:
    """
    Returns whether the given node is an access node of a view of the container ``viewed`` accesses.

    :param state: The state containing both nodes.
    :param node: The candidate view access node.
    :param viewed: The access node of the viewed container.
    :return: True if ``node`` views the container of ``viewed``.
    """
    if not isinstance(node, nodes.AccessNode) or not isinstance(state.sdfg.arrays[node.data], data.View):
        return False
    view_edge = sdutil.get_view_edge(state, node)
    return view_edge is not None and viewed in (view_edge.src, view_edge.dst)


@make_properties
@transformation.explicit_cf_compatible
class InlineSDFG(transformation.SingleStateTransformation):
    """
    Inlines a single-state nested SDFG into a top-level SDFG.

    In particular, the steps taken are:

        1. All transient arrays become transients of the parent
        2. If a source/sink node is one of the inputs/outputs:

            a. Remove it
            b. Reconnect through external edges (map/accessnode)
            c. Replace and reoffset memlets with external data descriptor

        3. If other nodes carry the names of inputs/outputs:

            a. Replace data with external data descriptor
            b. Replace and reoffset memlets with external data descriptor

        4. If source/sink node is not connected to a source/destination, and
           the nested SDFG is in a scope, connect to scope with empty memlets
        5. Remove all unused external inputs/output memlet paths
        6. Remove isolated nodes resulting from previous step
    """

    nested_sdfg = transformation.PatternNode(nodes.NestedSDFG)

    @staticmethod
    def annotates_memlets():
        return True

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.nested_sdfg)]

    @staticmethod
    def _check_strides(
        inner_strides: list[symbolic.SymbolicType],
        outer_strides: list[symbolic.SymbolicType],
        memlet: Memlet,
        nested_sdfg: nodes.NestedSDFG,
    ) -> bool:
        """
        Returns True if the strides of the inner array can be matched
        to the strides of the outer array upon inlining. Takes into
        consideration memlet (un)squeeze and nested SDFG symbol mapping.

        :param inner_strides: The strides of the array inside the nested SDFG.
        :param outer_strides: The strides of the array in the external SDFG.
        :param nested_sdfg: Nested SDFG node with symbol mapping.
        :return: True if all strides match, False otherwise.
        """
        # Replace all inner symbols based on symbol mapping
        istrides = list(inner_strides)

        def replfunc(mapping):
            for i, s in enumerate(istrides):
                if symbolic.issymbolic(s):
                    istrides[i] = s.subs(mapping)

        symbolic.safe_replace(nested_sdfg.symbol_mapping, replfunc)

        if istrides == list(outer_strides):
            return True

        # Take unsqueezing into account
        dims_to_ignore = [i for i, s in enumerate(memlet.subset.size()) if s == 1]
        ostrides = [os for i, os in enumerate(outer_strides) if i not in dims_to_ignore]

        if len(ostrides) == 0:
            ostrides = [1]

        if len(ostrides) != len(istrides):
            return False

        return all(istr == ostr for istr, ostr in zip(istrides, ostrides))

    @staticmethod
    def _shared_connectors(
        state: SDFGState, sdfg: SDFG, nested_sdfg: nodes.NestedSDFG, candidates: set[str]
    ) -> set[str]:
        """
        Returns the connectors that are both inputs and outputs of the nested SDFG, are bound to the same outer
        container with the same offsets, and whose inner access nodes can be kept as they are upon inlining. Such
        access nodes may be read and written in any order, since reads and writes of the connector resolve to the
        same outer memory after inlining.

        :param state: The state containing the nested SDFG node.
        :param sdfg: The SDFG containing ``state``.
        :param nested_sdfg: The nested SDFG node.
        :param candidates: Names of connectors that are both input and output connectors.
        :return: The subset of ``candidates`` that fulfill the above conditions.
        """
        nstate: SDFGState = nested_sdfg.sdfg.nodes()[0]
        result = set()
        for conn in candidates:
            desc = nested_sdfg.sdfg.arrays[conn]
            in_edge = next(state.in_edges_by_connector(nested_sdfg, conn))
            out_edge = next(state.out_edges_by_connector(nested_sdfg, conn))
            imem, omem = in_edge.data, out_edge.data
            if imem.is_empty() or omem.is_empty() or imem.data != omem.data:
                continue
            if isinstance(sdfg.arrays[imem.data], data.View) or isinstance(desc, (data.View, data.Structure)):
                continue
            if imem.other_subset is not None or omem.other_subset is not None:
                continue
            # Inner indices address the outer container itself, whichever part of it each edge covers
            if not desc.is_equivalent(sdfg.arrays[imem.data]):
                continue
            # Inner access nodes must not be in a scope or copy from/to data other than views of the connector
            accesses = [n for n in nstate.data_nodes() if n.data == conn]
            if not accesses or any(nstate.entry_node(n) is not None for n in accesses):
                continue
            if any(
                not _is_view_of(nstate, neighbor, n)
                for n in accesses
                for neighbor in itertools.chain(nstate.predecessors(n), nstate.successors(n))
                if isinstance(neighbor, (nodes.AccessNode, nodes.LibraryNode))
            ):
                continue
            result.add(conn)
        return result

    @staticmethod
    def _can_drop_shared_paths(
        state: SDFGState, nested_sdfg: nodes.NestedSDFG, conn: str, no_source: bool, no_sink: bool
    ) -> bool:
        """
        Checks whether a shared input/output connector (see ``_shared_connectors``) without a source (or sink) access
        node in the nested SDFG can be inlined. In that case, the outer input (or output) memlet path of the connector
        is removed upon inlining and the inner access nodes become access nodes of the outer container. This is only
        safe if no outer dataflow has to be ordered before (or after) the inlined nodes through that path.

        :param state: The state containing the nested SDFG node.
        :param nested_sdfg: The nested SDFG node.
        :param conn: The shared connector name.
        :param no_source: True if the connector has no valid source access node in the nested SDFG.
        :param no_sink: True if the connector has no valid sink access node in the nested SDFG.
        :return: True if the outer paths can be removed, False otherwise.
        """
        # Outer producers of the input would otherwise be reconnected into the inlined nodes (or lose their
        # ordering with them), and outer consumers of the output likewise
        if no_source:
            root = state.memlet_path(next(state.in_edges_by_connector(nested_sdfg, conn)))[0].src
            if not isinstance(root, nodes.AccessNode) or state.in_degree(root) > 0:
                return False
        if no_sink:
            terminal = state.memlet_path(next(state.out_edges_by_connector(nested_sdfg, conn)))[-1].dst
            if not isinstance(terminal, nodes.AccessNode) or state.out_degree(terminal) > 0:
                return False
        return True

    def can_be_applied(self, graph: SDFGState, expr_index, sdfg, permissive=False):
        nested_sdfg = self.nested_sdfg
        if nested_sdfg.no_inline:
            return False
        if len(nested_sdfg.sdfg.nodes()) != 1 or not isinstance(nested_sdfg.sdfg.nodes()[0], SDFGState):
            return False

        # Ensure every connector has one incoming/outgoing edge and that it
        # is not empty
        in_connectors = set()
        out_connectors = set()
        for edge in graph.in_edges(nested_sdfg):
            if edge.dst_conn in in_connectors:
                return False
            if edge.data.is_empty() and not isinstance(edge.src, nodes.EntryNode):
                return False
            # NOTE: Empty memlets do not attach to connectors
            if edge.dst_conn or not edge.data.is_empty():
                in_connectors.add(edge.dst_conn)
        for edge in graph.out_edges(nested_sdfg):
            if edge.src_conn in out_connectors:
                return False
            if edge.data.is_empty() and not isinstance(edge.dst, nodes.ExitNode):
                return False
            # NOTE: Empty memlets do not attach to connectors
            if edge.src_conn or not edge.data.is_empty():
                out_connectors.add(edge.src_conn)

        shared_connectors = self._shared_connectors(graph, sdfg, nested_sdfg, in_connectors & out_connectors)

        # Ensure output connectors have no additional outputs (if in a scope),
        # and ensure no two connectors are directly connected to each other
        if graph.entry_node(nested_sdfg) is not None:
            all_connectors = in_connectors | out_connectors
            nstate = nested_sdfg.sdfg.node(0)
            for node in nstate.nodes():
                if isinstance(node, nodes.AccessNode):
                    if (
                        node.data in out_connectors
                        and node.data not in shared_connectors
                        and nstate.out_degree(node) > 0
                        and (node.data not in in_connectors or nstate.in_degree(node) > 0)
                    ):
                        return False
                    if node.data in in_connectors and any(
                        e.dst.data in all_connectors
                        for e in nstate.out_edges(node)
                        if isinstance(e.dst, nodes.AccessNode)
                    ):
                        return False

        # Ensure that every connector has at least one corresponding access
        # node in the (nested) SDFG. Otherwise, inlining is not possible.
        inp_data = {conn: set() for conn in in_connectors}
        for e in graph.in_edges(nested_sdfg):
            src = graph.memlet_path(e)[0].src
            if isinstance(src, nodes.AccessNode):
                inp_data[e.dst_conn].add(src.data)
        out_data = dict()
        for e in graph.out_edges(nested_sdfg):
            dst = graph.memlet_path(e)[-1].dst
            if isinstance(dst, nodes.AccessNode):
                out_data[dst.data] = e.src_conn
        rem_inpconns = dc(in_connectors)
        rem_outconns = dc(out_connectors)
        nstate: SDFGState = nested_sdfg.sdfg.nodes()[0]
        # Verify that all connectors have a corresponding access node that is valid
        valid_inpconns = set()
        valid_outconns = set()
        for node in nstate.nodes():
            if isinstance(node, nodes.AccessNode):
                if node.data not in valid_inpconns and node.data in in_connectors:
                    if nstate.entry_node(node) is not None:
                        pass  # Invalid matching node, in scope
                    elif nstate.in_degree(node) > 0:
                        pass  # Invalid matching node, has incoming edges
                    else:
                        valid_inpconns.add(node.data)
                if node.data not in valid_outconns and node.data in out_connectors:
                    if nstate.entry_node(node) is not None:
                        pass  # Invalid matching node, in scope
                    elif nstate.out_degree(node) > 0:
                        pass  # Invalid matching node, has outgoing edges
                    else:
                        valid_outconns.add(node.data)
                if node.data in rem_inpconns:
                    rem_inpconns.remove(node.data)
                if node.data in rem_outconns:
                    rem_outconns.remove(node.data)
        # A shared connector may lack a source or sink access node, if its outer path can be dropped safely
        for conn in shared_connectors & ((in_connectors - valid_inpconns) | (out_connectors - valid_outconns)):
            no_source, no_sink = conn not in valid_inpconns, conn not in valid_outconns
            if not self._can_drop_shared_paths(graph, nested_sdfg, conn, no_source, no_sink):
                return False
            valid_inpconns.add(conn)
            valid_outconns.add(conn)
        if len(valid_inpconns) != len(in_connectors) or len(valid_outconns) != len(out_connectors):
            return False
        if len(rem_outconns) > 0:
            # Check if remaining outputs would disconnect anything or can be pruned
            for conn in rem_outconns:
                for e in graph.out_edges_by_connector(nested_sdfg, conn):
                    if graph.out_degree(e.dst) > 0:
                        return False

        if len(rem_inpconns) > 0:
            for inpconn in list(rem_inpconns):
                for access in inp_data[inpconn]:
                    if access in out_data.keys():
                        rem_inpconns.remove(inpconn)
                        break
        if len(rem_inpconns) > 0:
            # Check if remaining inputs would disconnect anything or can be pruned
            for conn in rem_inpconns:
                for e in graph.in_edges_by_connector(nested_sdfg, conn):
                    if graph.in_degree(e.src) > 0:
                        return False

        # Legacy nested SDFGs must first be converted with ``dealias.convert_legacy_nested_sdfgs``
        windowed = dealias.windowed_connectors(nested_sdfg.sdfg)
        if windowed:
            warnings.warn(
                f'Nested SDFG "{nested_sdfg.label}" was not inlined because its connectors '
                f"{sorted(windowed)} describe a window of the outer container rather than the container "
                "itself, as nested SDFGs built under the earlier semantics do. Convert them first with "
                "`dace.sdfg.dealias.convert_legacy_nested_sdfgs(sdfg)`."
            )
            return False

        return True

    def _remove_edge_path(
        self, state: SDFGState, edge_map: dict[str, MultiConnectorEdge], unused: set[str], reverse: bool = False
    ) -> list[MultiConnectorEdge]:
        """Remove all edges along a path, until memlet tree contains siblings
        that should not be removed. Removes resulting isolated nodes as
        well. Operates in place.

        :param state: The state in which to remove edges.
        :param edge_map: Mapping from identifier to edge, used as a
                         predicate for removal.
        :param unused: Set of edge identifiers to remove.
        :param reverse: If False, removes forward in path, otherwise
                        backward.
        :return: List of edges from removed nodes at the path's end.
        """

        if reverse:
            edge_func = lambda e: state.out_edges(e.src)
            edge_pred = lambda pedge, e: e.src_conn == pedge.src_conn
        else:
            edge_func = lambda e: state.in_edges(e.dst)
            edge_pred = lambda pedge, e: e.dst_conn == pedge.dst_conn

        result = []

        for identifier, edge in edge_map.items():
            if identifier in unused:
                path = state.memlet_path(edge)
                pedge = None
                for i, pedge in enumerate(reversed(path) if reverse else path):
                    # If there are no other edges, it is safe to remove
                    if len([e for e in edge_func(pedge) if edge_pred(pedge, e)]) == 1:
                        # Remove connectors as well
                        state.remove_edge_and_connectors(pedge)
                        # If both are scope nodes and no more edges connect them, add empty memlet
                        if isinstance(pedge.src, (nodes.EntryNode, nodes.ExitNode)) and isinstance(
                            pedge.dst, (nodes.EntryNode, nodes.ExitNode)
                        ):
                            state.add_nedge(pedge.src, pedge.dst, Memlet())
                    else:
                        if i > 0:
                            # The scope connector on the near side of this edge lost its counterpart in the
                            # previous step, so the edge must go even though the far side is still in use
                            state.remove_edge(pedge)
                            if reverse:
                                pedge.dst.remove_in_connector(pedge.dst_conn)
                            else:
                                pedge.src.remove_out_connector(pedge.src_conn)
                            if (
                                isinstance(pedge.src, (nodes.EntryNode, nodes.ExitNode))
                                and isinstance(pedge.dst, (nodes.EntryNode, nodes.ExitNode))
                                and not state.edges_between(pedge.src, pedge.dst)
                            ):
                                state.add_nedge(pedge.src, pedge.dst, Memlet())
                        break
                else:  # Reached terminus without breaking, remove external node
                    if pedge is not None:
                        node = pedge.src if reverse else pedge.dst

                        # Keep track of edges on the other end of these nodes,
                        # they will be used to reconnect to first/last
                        # occurrence of access nodes in the inlined subgraph.
                        if reverse:
                            result.extend(state.in_edges(node))
                        else:
                            result.extend(state.out_edges(node))

                        state.remove_node(node)

        return result

    def apply(self, state: SDFGState, sdfg: SDFG):
        nsdfg_node = self.nested_sdfg
        nsdfg: SDFG = nsdfg_node.sdfg

        nstate: SDFGState = nsdfg.nodes()[0]

        nsdfg_scope_entry = state.entry_node(nsdfg_node)
        nsdfg_scope_exit = state.exit_node(nsdfg_scope_entry) if nsdfg_scope_entry is not None else None
        enclosing_scopes: list[tuple[nodes.EntryNode, nodes.ExitNode]] = []
        entry = nsdfg_scope_entry
        while entry is not None:
            enclosing_scopes.append((entry, state.exit_node(entry)))
            entry = state.entry_node(entry)

        #######################################################
        # Collect and update top-level SDFG metadata

        # Global/init/exit code
        for loc, code in nsdfg.global_code.items():
            sdfg.append_global_code(code.code, loc)
        for loc, code in nsdfg.init_code.items():
            sdfg.append_init_code(code.code, loc)
        for loc, code in nsdfg.exit_code.items():
            sdfg.append_exit_code(code.code, loc)

        # Callbacks and other types
        sdfg._callback_mapping.update(nsdfg.callback_mapping)

        # Environments
        for node in nstate.nodes():
            if isinstance(node, nodes.CodeNode):
                node.environments |= nsdfg_node.environments

        # Collect isolated nodes before inlining
        isolated_nodes = {n for n in state.data_nodes() if state.degree(n) == 0}

        # Find original source/destination edges (there is only one edge per
        # connector, according to match)
        inputs: dict[str, MultiConnectorEdge] = {}
        outputs: dict[str, MultiConnectorEdge] = {}
        views: dict[str, tuple[str, Memlet]] = {}
        input_set: dict[str, str] = {}
        output_set: dict[str, str] = {}
        for e in state.in_edges(nsdfg_node):
            inputs[e.dst_conn] = e
            input_set[e.data.data] = e.dst_conn
            if isinstance(e.src, nodes.AccessNode):
                d = e.src.data
                if d in sdfg.arrays and isinstance(sdfg.arrays[d], data.View):
                    ve = sdutil.get_view_edge(state, e.src)
                    arr = state.memlet_tree(ve).root().edge.src.data
                    srcset = ve.data.src_subset
                    dstset = ve.data.dst_subset
                    mem = dc(ve.data)
                    mem.data = arr
                    mem.subset = srcset
                    mem.other_subset = dstset
                    views[d] = (arr, mem)
        for e in state.out_edges(nsdfg_node):
            outputs[e.src_conn] = e
            output_set[e.data.data] = e.src_conn
            if isinstance(e.dst, nodes.AccessNode):
                d = e.dst.data
                if d in sdfg.arrays and isinstance(sdfg.arrays[d], data.View):
                    ve = sdutil.get_view_edge(state, e.dst)
                    arr = state.memlet_tree(ve).root().edge.dst.data
                    srcset = ve.data.src_subset
                    dstset = ve.data.dst_subset
                    mem = dc(ve.data)
                    mem.data = arr
                    mem.subset = dstset
                    mem.other_subset = srcset
                    views[d] = (arr, mem)

        # Replace symbols using invocation symbol mapping
        # Two-step replacement (N -> __dacesym_N --> map[N]) to avoid clashes
        symbolic.safe_replace(nsdfg_node.symbol_mapping, nsdfg.replace_dict)

        # The replacement restates the descriptors of this SDFG and the symbol mappings of the nested SDFGs within,
        # but not the connector descriptors inside those. Symbol mapping entries that are not plain symbols (e.g.,
        # ``{'M': 20}``) are kept on the node rather than folded, so an inner nested SDFG connected to ``X[M, K]`` still
        # reads ``[M, K]`` while ``X`` became ``X[20, K]``. Integrating the nested SDFGs restates those connectors.
        dealias.integrate_nested_sdfgs_within(nsdfg)

        # Access nodes that need to be reshaped
        reshapes: set[str] = set()
        for aname, array in nsdfg.arrays.items():
            if array.transient:
                continue
            edge = None
            if aname in inputs:
                edge = inputs[aname]
                if len(array.shape) > len(edge.data.subset):
                    reshapes.add(aname)
                    continue
            if aname in outputs:
                edge = outputs[aname]
                if len(array.shape) > len(edge.data.subset):
                    reshapes.add(aname)
                    continue
            if edge is not None and not InlineSDFG._check_strides(
                array.strides, sdfg.arrays[edge.data.data].strides, edge.data, nsdfg_node
            ):
                reshapes.add(aname)
                continue
            # A connector may keep an ``offset`` of its own -- the origin of the index space the memlets inside are
            # written in, e.g., to keep one-based indices -- which only a view of the container carries over
            if (
                edge is not None
                and isinstance(array, data.Array)
                and isinstance(sdfg.arrays[edge.data.data], data.Array)
                and list(array.offset) != list(sdfg.arrays[edge.data.data].offset)
            ):
                reshapes.add(aname)
        # Among the nodes needing reshapes are any input/output nodes directly being used by library nodes. The shape
        # influences the behavior of the access nodes and thus the reshapes through views are necessary.
        for node in nstate.nodes():
            if isinstance(node, nodes.LibraryNode):
                for ie in nstate.in_edges(node):
                    root = nstate.memlet_tree(ie).root().edge
                    if isinstance(root.src, nodes.AccessNode) and root.src.data in inputs:
                        ndesc = nsdfg.arrays[root.src.data]
                        outer_desc = sdfg.arrays[inputs[root.src.data].data.data]
                        if ndesc.shape != outer_desc.shape or ndesc.strides != outer_desc.strides:
                            reshapes.add(root.src.data)
                for oe in nstate.out_edges(node):
                    root = nstate.memlet_tree(oe).root().edge
                    if isinstance(root.dst, nodes.AccessNode) and root.dst.data in outputs:
                        ndesc = nsdfg.arrays[root.dst.data]
                        outer_desc = sdfg.arrays[outputs[root.dst.data].data.data]
                        if ndesc.shape != outer_desc.shape or ndesc.strides != outer_desc.strides:
                            reshapes.add(root.dst.data)

        # All transients become transients of the parent (if data already
        # exists, find new name)
        # A connector of a code node may not share a name with data either (see validation), and the code nodes of
        # the nested state join the parent too.
        taken = set(sdfg.arrays) | set(sdfg.symbols) | set(sdfg.constants)
        rename_clashing_tasklet_connectors(nsdfg, taken)
        for block in (*sdfg.states(), nstate):
            for node in block.nodes():
                if isinstance(node, nodes.CodeNode) and not isinstance(node, (nodes.NestedSDFG, nodes.LibraryNode)):
                    taken.update(node.in_connectors, node.out_connectors)
        # Mapping from nested transient name to top-level name
        transients: dict[str, str] = {}
        for node in nstate.nodes():
            if isinstance(node, nodes.AccessNode):
                datadesc = nsdfg.arrays[node.data]
                if node.data not in transients and datadesc.transient:
                    new_name = node.data
                    if new_name in taken:
                        new_name = f"{nsdfg.label}_{node.data}"

                    name = sdfg.add_datadesc(new_name, datadesc, find_new_name=True)
                    transients[node.data] = name

        # Collect nodes to add to top-level graph
        new_incoming_edges: dict[nodes.Node, MultiConnectorEdge] = {}
        new_outgoing_edges: dict[nodes.Node, MultiConnectorEdge] = {}

        source_accesses = set()
        sink_accesses = set()
        for node in nstate.source_nodes():
            if isinstance(node, nodes.AccessNode) and node.data not in transients and node.data not in reshapes:
                try:
                    new_incoming_edges[node] = inputs[node.data]
                    source_accesses.add(node)
                except KeyError:
                    pass
        for node in nstate.sink_nodes():
            if isinstance(node, nodes.AccessNode) and node.data not in transients and node.data not in reshapes:
                try:
                    new_outgoing_edges[node] = outputs[node.data]
                    sink_accesses.add(node)
                except KeyError:
                    pass

        # All constants (and associated transients) become constants of the parent
        renamed_constants: dict[str, str] = {}
        for cstname, (csttype, cstval) in nsdfg.constants_prop.items():
            if cstname in sdfg.constants:
                if cstname in transients:
                    newname = transients[cstname]
                else:
                    newname = sdfg.find_new_constant(cstname)
                    transients[cstname] = newname
                    renamed_constants[cstname] = newname
                sdfg.constants_prop[newname] = (csttype, cstval)
            else:
                sdfg.constants_prop[cstname] = (csttype, cstval)
        # Renames the constants in code and memlets
        if renamed_constants:
            nsdfg.replace_dict(renamed_constants)

        #######################################################
        # Replace data on inlined SDFG nodes/edges

        # Replace data names with their top-level counterparts
        repldict = {}
        repldict.update(transients)
        repldict.update({k: v.data.data for k, v in itertools.chain(inputs.items(), outputs.items())})

        # Add views whenever reshapes are necessary
        for dname in reshapes:
            desc = nsdfg.arrays[dname]
            # To avoid potential confusion, rename protected __return keyword
            if dname.startswith("__return"):
                newname = f"{nsdfg.name}_ret{dname[8:]}"
            else:
                newname = dname
            newname, _ = sdfg.add_view(
                newname,
                desc.shape,
                desc.dtype,
                storage=desc.storage,
                strides=desc.strides,
                offset=desc.offset,
                debuginfo=desc.debuginfo,
                allow_conflicts=desc.allow_conflicts,
                total_size=desc.total_size,
                alignment=desc.alignment,
                may_alias=desc.may_alias,
                find_new_name=True,
            )
            repldict[dname] = newname

        orig_data: dict[nodes.AccessNode | MultiConnectorEdge, str] = {}
        for node in nstate.nodes():
            if isinstance(node, nodes.AccessNode):
                if "." in node.data:
                    parts = node.data.split(".")
                    root_container = parts[0]
                    if root_container in repldict:
                        orig_data[node] = node.data
                        full_data = [repldict[root_container]] + parts[1:]
                        node.data = ".".join(full_data)
                elif node.data in repldict:
                    orig_data[node] = node.data
                    node.data = repldict[node.data]
        for edge in nstate.edges():
            if edge.data.data is not None and "." in edge.data.data:
                parts = edge.data.data.split(".")
                root_container = parts[0]
                if root_container in repldict:
                    orig_data[edge] = edge.data.data
                    full_data = [repldict[root_container]] + parts[1:]
                    edge.data.data = ".".join(full_data)
            elif edge.data.data in repldict:
                orig_data[edge] = edge.data.data
                edge.data.data = repldict[edge.data.data]

        # Add extra access nodes for out/in view nodes
        inv_reshapes = {repldict[r]: r for r in reshapes}
        for node in nstate.nodes():
            if isinstance(node, nodes.AccessNode) and node.data in inv_reshapes:
                if nstate.in_degree(node) > 0 and nstate.out_degree(node) > 0:
                    # Such a node has to be in the output set
                    edge = outputs[inv_reshapes[node.data]]

                    # Redirect outgoing edges through access node
                    out_edges = list(nstate.out_edges(node))
                    anode = nstate.add_access(edge.data.data)
                    vnode = nstate.add_access(node.data)
                    nstate.add_nedge(node, anode, edge.data)
                    nstate.add_nedge(anode, vnode, edge.data)
                    for e in out_edges:
                        nstate.remove_edge(e)
                        nstate.add_edge(vnode, e.src_conn, e.dst, e.dst_conn, e.data)

        #######################################################
        # Add nested SDFG into top-level SDFG

        # Add nested nodes into original state
        subgraph = SubgraphView(nstate, [n for n in nstate.nodes() if n not in (source_accesses | sink_accesses)])
        state.add_nodes_from(subgraph.nodes())
        for edge in subgraph.edges():
            state.add_edge(edge.src, edge.src_conn, edge.dst, edge.dst_conn, Memlet.from_memlet(edge.data))

        #######################################################
        # Reconnect inlined SDFG

        # If both source and sink nodes are inputs/outputs, reconnect once
        edges_to_ignore = self._modify_access_to_access(new_incoming_edges, nsdfg, nstate, state, orig_data)
        edges_to_ignore |= self._modify_access_to_access(
            new_outgoing_edges, nsdfg, nstate, state, orig_data, False, edges_to_ignore
        )

        source_to_outer = {n: e.src for n, e in new_incoming_edges.items()}
        sink_to_outer = {n: e.dst for n, e in new_outgoing_edges.items()}
        # If a source/sink node is one of the inputs/outputs, reconnect it,
        # replacing memlets in outgoing/incoming paths
        modified_edges = set()
        modified_edges |= self._modify_memlet_path(
            new_incoming_edges, nstate, state, sink_to_outer, True, edges_to_ignore
        )
        modified_edges |= self._modify_memlet_path(
            new_outgoing_edges, nstate, state, source_to_outer, False, edges_to_ignore
        )

        # Reshape: add connections to viewed data
        self._modify_reshape_data(reshapes, repldict, inputs, nstate, state, True)
        self._modify_reshape_data(reshapes, repldict, outputs, nstate, state, False)

        # Modify all other internal edges pertaining to input/output nodes
        for node in subgraph.nodes():
            if isinstance(node, nodes.AccessNode):
                if node.data in input_set or node.data in output_set:
                    if node.data in input_set:
                        outer_edge = inputs[input_set[node.data]]
                    else:
                        outer_edge = outputs[output_set[node.data]]

                    # In case of Views, add connections
                    # to the corresponding Arrays
                    if node.data in views:
                        nview = state.add_access(node.data)
                        for e in state.out_edges(node):
                            helpers.redirect_edge(state, e, nview)
                        arr, mem = views[node.data]
                        narr = state.add_access(arr)
                        # Through ``views`` connectors: an unbound view access node rebinds the whole container
                        state.add_edge(node, "views", narr, None, dc(mem))
                        state.add_edge(narr, None, nview, "views", dc(mem))

        # If source/sink node is not connected to a source/destination access
        # node, and the nested SDFG is in a scope, connect to scope with empty
        # memlets
        if nsdfg_scope_entry is not None:
            for node in subgraph.nodes():
                if state.in_degree(node) == 0:
                    state.add_edge(nsdfg_scope_entry, None, node, None, Memlet())
                if state.out_degree(node) == 0:
                    state.add_edge(node, None, nsdfg_scope_exit, None, Memlet())

        # Replace nested SDFG parents with new SDFG
        for node in nstate.nodes():
            if isinstance(node, nodes.NestedSDFG):
                node.sdfg.parent = state
                node.sdfg.parent_sdfg = sdfg
                node.sdfg.parent_nsdfg_node = node

        # Remove all unused external inputs/output memlet paths, as well as
        # resulting isolated nodes
        inverse_repldict = {v: k for k, v in repldict.items()}
        removed_in_edges = self._remove_edge_path(
            state, inputs, set(inputs.keys()) - {inverse_repldict[n.data] for n in source_accesses}, reverse=True
        )
        unsunk_outputs = set(outputs.keys()) - {inverse_repldict[n.data] for n in sink_accesses}
        # An output without a sink access node (a shared connector written, then read) keeps its path through the
        # enclosing scope's exit
        scope_outputs = {
            conn: e
            for conn, e in outputs.items()
            if conn in unsunk_outputs and conn is not None and e.dst is nsdfg_scope_exit
        }
        removed_out_edges = self._remove_edge_path(state, outputs, unsunk_outputs - set(scope_outputs), reverse=False)

        # Re-add in/out edges to first/last nodes in subgraph
        order = [x for x in nx.topological_sort(nstate._nx) if isinstance(x, nodes.AccessNode)]
        for edge in removed_in_edges:
            # Find first access node that refers to this edge
            try:
                node = next(
                    n
                    for n in order
                    if n.data == edge.data.data or ("." in n.data and n.data.split(".")[0] == edge.data.data)
                )
            except StopIteration:
                continue
                # raise NameError(f'Access node with data "{edge.data.data}" not found in'
                #                 f' nested SDFG "{nsdfg.name}" while inlining '
                #                 '(reconnecting inputs)')
            if node.data != edge.data.data:
                anode = state.add_access(edge.data.data)
                state.add_edge(edge.src, edge.src_conn, anode, edge.dst_conn, edge.data)
                state.add_edge(anode, None, node, None, Memlet())
            else:
                state.add_edge(edge.src, edge.src_conn, node, edge.dst_conn, edge.data)
            # Fission state if necessary
            cc = utils.weakly_connected_component(state, node)
            if not any(n in cc for n in subgraph.nodes()):
                helpers.state_fission(cc)
        for edge in removed_out_edges:
            # Find last access node that refers to this edge
            try:
                node = next(
                    n
                    for n in reversed(order)
                    if n.data == edge.data.data or ("." in n.data and n.data.split(".")[0] == edge.data.data)
                )
            except StopIteration:
                continue
                # raise NameError(f'Access node with data "{edge.data.data}" not found in'
                #                 f' nested SDFG "{nsdfg.name}" while inlining '
                #                 '(reconnecting outputs)')
            if node.data != edge.data.data:
                anode = state.add_access(edge.data.data)
                state.add_edge(node, None, anode, None, Memlet())
                state.add_edge(anode, edge.src_conn, edge.dst, edge.dst_conn, edge.data)
            else:
                state.add_edge(node, edge.src_conn, edge.dst, edge.dst_conn, edge.data)
            # Fission state if necessary
            cc = utils.weakly_connected_component(state, node)
            if not any(n in cc for n in subgraph.nodes()):
                cc2 = SubgraphView(state, [n for n in state.nodes() if n not in cc])
                state = helpers.state_fission(cc2)

        # The last written inlined access node of each such output feeds the scope exit instead
        for conn, edge in scope_outputs.items():
            candidates = [n for n in reversed(order) if n.data == edge.data.data and n in state.nodes()]
            last = next((n for n in candidates if state.in_degree(n) > 0), next(iter(candidates), None))
            if last is None:
                self._remove_edge_path(state, {conn: edge}, {conn}, reverse=False)
                continue
            state.remove_edge(edge)
            state.add_edge(last, None, edge.dst, edge.dst_conn, dc(edge.data))

        #######################################################
        # Remove nested SDFG node
        state.remove_node(nsdfg_node)
        # Supports a nested SDFG without nodes, which leaves its enclosing scope empty
        for entry, exit_node in enclosing_scopes:
            if entry in state.nodes():
                if state.out_degree(entry) > 0 or state.in_degree(exit_node) > 0:
                    break
                state.remove_node(entry)
                state.remove_node(exit_node)

        # Remove newly-generated isolated nodes if exist
        for dnode in state.data_nodes():
            if state.degree(dnode) == 0 and dnode not in isolated_nodes:
                state.remove_node(dnode)

        sdfg._cfg_list = sdfg.reset_cfg_list()

    def _modify_access_to_access(
        self,
        input_edges: dict[nodes.Node, MultiConnectorEdge],
        nsdfg: SDFG,
        nstate: SDFGState,
        state: SDFGState,
        orig_data: dict[nodes.AccessNode | MultiConnectorEdge, str],
        inputs: bool = True,
        edges_to_ignore: set[MultiConnectorEdge] = None,
    ) -> set[MultiConnectorEdge]:
        """
        Deals with access->access edges where both sides are non-transient.
        """
        nsdfg_node = nstate.parent.parent_nsdfg_node
        edges_to_ignore = edges_to_ignore or set()
        result = set()
        edges = input_edges
        while edges:
            new_edges = {}
            for node, top_edge in edges.items():
                if inputs:
                    for inner_edge in nstate.out_edges(node):
                        if inner_edge in edges_to_ignore:
                            continue
                        if inner_edge.dst not in orig_data:
                            continue
                        inner_data = orig_data[inner_edge.dst]
                        if isinstance(inner_edge.dst, nodes.AccessNode) and not nsdfg.arrays[inner_data].transient:
                            matching_edge: MultiConnectorEdge = next(
                                state.out_edges_by_connector(nsdfg_node, inner_data)
                            )
                            # Create memlet by renaming the data container
                            _rename_copy_memlet(inner_edge, nstate, top_edge.data.data, data_is_src=True)
                            if len(nstate.out_edges(inner_edge.dst)) > 0:
                                if node.data == inner_edge.dst.data:
                                    new_edges[inner_edge.dst] = top_edge
                                else:
                                    new_edges[inner_edge.dst] = matching_edge
                            result.add(inner_edge)
                else:
                    for inner_edge in nstate.in_edges(node):
                        if inner_edge in edges_to_ignore:
                            continue
                        if inner_edge.src not in orig_data:
                            continue
                        inner_data = orig_data[inner_edge.src]
                        if isinstance(inner_edge.src, nodes.AccessNode) and not nsdfg.arrays[inner_data].transient:
                            matching_edge: MultiConnectorEdge = next(
                                state.out_edges_by_connector(nsdfg_node, inner_data)
                            )
                            # Create memlet by renaming the data container
                            _rename_copy_memlet(inner_edge, nstate, top_edge.data.data, data_is_src=False)
                            if len(nstate.out_edges(inner_edge.src)) > 0:
                                if node.data == inner_edge.src.data:
                                    new_edges[inner_edge.src] = top_edge
                                else:
                                    new_edges[inner_edge.src] = matching_edge
                            result.add(inner_edge)

            edges = new_edges

        return result

    def _modify_memlet_path(
        self,
        new_edges: dict[nodes.Node, MultiConnectorEdge],
        nstate: SDFGState,
        state: SDFGState,
        inner_to_outer: dict[nodes.Node, MultiConnectorEdge],
        inputs: bool,
        edges_to_ignore: set[MultiConnectorEdge],
    ) -> set[MultiConnectorEdge]:
        """Modifies memlet paths in an inlined SDFG. Returns set of modified
        edges.
        """
        result = set()
        for node, top_edge in new_edges.items():
            inner_edges = nstate.out_edges(node) if inputs else nstate.in_edges(node)
            for inner_edge in inner_edges:
                new_memlet = inner_edge.data
                # Only rename the connector's own container
                if inner_edge not in edges_to_ignore and new_memlet.data == node.data:
                    new_memlet.data = top_edge.data.data
                if inputs:
                    if inner_edge.dst in inner_to_outer:
                        dst = inner_to_outer[inner_edge.dst]
                    else:
                        dst = inner_edge.dst

                    new_edge = state.add_edge(top_edge.src, top_edge.src_conn, dst, inner_edge.dst_conn, new_memlet)
                    mtree = state.memlet_tree(new_edge)
                else:
                    if inner_edge.src in inner_to_outer:
                        # don't add edges twice
                        continue

                    new_edge = state.add_edge(
                        inner_edge.src, inner_edge.src_conn, top_edge.dst, top_edge.dst_conn, new_memlet
                    )
                    mtree = state.memlet_tree(new_edge)

                # Modify all memlets going forward/backward
                def traverse(mtree_node, inner_name=node.data, outer_name=top_edge.data.data):
                    result.add(mtree_node.edge)
                    if mtree_node.edge.data.data == inner_name:
                        mtree_node.edge.data.data = outer_name
                    for child in mtree_node.children:
                        traverse(child)

                result.add(new_edge)
                for child in mtree.children:
                    traverse(child)

        return result

    def _modify_reshape_data(
        self,
        reshapes: set[str],
        repldict: dict[str, str],
        new_edges: dict[str, MultiConnectorEdge],
        nstate: SDFGState,
        state: SDFGState,
        inputs: bool,
    ):
        anodes = nstate.source_nodes() if inputs else nstate.sink_nodes()
        reshp = {repldict[r]: r for r in reshapes}
        for node in anodes:
            if not isinstance(node, nodes.AccessNode):
                continue
            if node.data not in reshp:
                continue
            edge = new_edges[reshp[node.data]]
            if inputs:
                state.add_edge(edge.src, edge.src_conn, node, "views", edge.data)
            else:
                state.add_edge(node, "views", edge.dst, edge.dst_conn, edge.data)


def _rename_copy_memlet(edge: MultiConnectorEdge, state: SDFGState, new_data: str, data_is_src: bool) -> None:
    """
    Renames the container an access-to-access memlet addresses, keeping both ends of the copy.

    The memlet may name either end. Rewriting only the name would leave whichever subset happens to
    be ``subset`` attached to the other end's descriptor, so the two sides are read off the edge
    first and put back on the side they belong to.

    :param edge: The edge whose memlet should be renamed.
    :param state: The state the edge lives in.
    :param new_data: The name the memlet should address.
    :param data_is_src: True if ``new_data`` names the source of the copy, False for the destination.
    :note: This function operates in-place on the edge's memlet.
    """
    memlet = edge.data
    src_subset = memlet.get_src_subset(edge, state)
    dst_subset = memlet.get_dst_subset(edge, state)
    memlet.data = new_data
    if src_subset is None or dst_subset is None:
        return
    memlet._is_data_src = data_is_src
    if data_is_src:
        memlet.subset, memlet.other_subset = src_subset, dst_subset
    else:
        memlet.subset, memlet.other_subset = dst_subset, src_subset


@make_properties
@transformation.explicit_cf_compatible
class InlineTransients(transformation.SingleStateTransformation):
    """
    Inlines all transient arrays that are not used anywhere else into a nested SDFG.
    """

    nsdfg = transformation.PatternNode(nodes.NestedSDFG)

    @staticmethod
    def annotates_memlets():
        return True

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.nsdfg)]

    @staticmethod
    def _candidates(sdfg: SDFG, graph: SDFGState, nsdfg: nodes.NestedSDFG) -> dict[str, str]:
        candidates = {}
        for e in graph.all_edges(nsdfg):
            if e.data.is_empty():
                continue
            conn = e.src_conn if e.src is nsdfg else e.dst_conn
            desc = sdfg.arrays[e.data.data]
            # Needs to be transient
            if not desc.transient:
                continue
            # Needs to be allocated in "Scope" or "Persistent" lifetime
            if desc.lifetime not in (
                dtypes.AllocationLifetime.Scope,
                dtypes.AllocationLifetime.Persistent,
                dtypes.AllocationLifetime.External,
            ):
                continue
            # If same transient is connected with multiple connectors, bail
            # for now
            if e.data.data in candidates and candidates[e.data.data] != conn:
                del candidates[e.data.data]
                continue
            # (for now) needs to use entire data descriptor (skipped due to
            # above check for multiple connectors)
            # if desc.shape != e.data.subset.size():
            #     continue
            candidates[e.data.data] = conn

        if not candidates:
            return candidates

        # Check for uses in other states
        for state in sdfg.states():
            if state is graph:
                continue
            for node in state.data_nodes():
                if node.data in candidates:
                    del candidates[node.data]

        if not candidates:
            return candidates

        # Check for uses in state
        access_nodes = set()
        for e in graph.in_edges(nsdfg):
            src = graph.memlet_path(e)[0].src
            if isinstance(src, nodes.AccessNode) and graph.in_degree(src) == 0:
                access_nodes.add(src)
        for e in graph.out_edges(nsdfg):
            dst = graph.memlet_path(e)[-1].dst
            if isinstance(dst, nodes.AccessNode) and graph.out_degree(dst) == 0:
                access_nodes.add(dst)
        for node in graph.data_nodes():
            if node.data in candidates and node not in access_nodes:
                del candidates[node.data]

        return candidates

    def can_be_applied(self, graph: SDFGState, expr_index: int, sdfg: SDFG, permissive: bool = False):
        nsdfg = self.nsdfg

        candidates = InlineTransients._candidates(sdfg, graph, nsdfg)
        return len(candidates) > 0

    def apply(self, state: SDFGState, sdfg: SDFG):
        nsdfg_node: nodes.NestedSDFG = self.nsdfg
        nsdfg: SDFG = nsdfg_node.sdfg
        toremove = InlineTransients._candidates(sdfg, state, nsdfg_node)

        for dname, cname in toremove.items():
            # Make nested SDFG data descriptors transient
            nsdfg.arrays[cname].transient = True

            # Remove connectors from node
            nsdfg_node.remove_in_connector(cname)
            nsdfg_node.remove_out_connector(cname)

            # Remove data descriptor from outer SDFG
            del sdfg.arrays[dname]

        # Remove edges from outer SDFG
        for e in state.in_edges(nsdfg_node):
            if e.data.data not in toremove:
                continue
            tree = state.memlet_tree(e)
            for te in tree:
                state.remove_edge_and_connectors(te)
            # Remove newly isolated node
            state.remove_node(tree.root().edge.src)

        for e in state.out_edges(nsdfg_node):
            if e.data.data not in toremove:
                continue
            tree = state.memlet_tree(e)
            for te in tree:
                state.remove_edge_and_connectors(te)
            # Remove newly isolated node
            state.remove_node(tree.root().edge.dst)


@make_properties
@transformation.explicit_cf_compatible
class RefineNestedAccess(transformation.SingleStateTransformation):
    """
    THIS TRANSFORMATION IS DEPRECATED AND WILL BE REMOVED IN A FUTURE VERSION.

    Reduces memlet shape when a memlet is connected to a nested SDFG, but not
    using all of the contents. Makes the outer memlet smaller in shape and
    ensures that the offsets in the nested SDFG start with zero.
    This helps with subsequent transformations on the outer SDFGs.

    For example, in the following program::

        @dace.program
        def func_a(y):
            return y[1:5] + 1

        @dace.program
        def main(x: dace.float32[N]):
            return func_a(x)

    The memlet pointing to ``func_a`` will contain all of ``x`` (``x[0:N]``),
    and it is offset to ``y[1:5]`` in the function, with ``y``'s size being
    ``N``. After the transformation, the memlet connected to the nested SDFG of
    ``func_a`` would contain ``x[1:5]`` directly and the internal ``y`` array
    would have a size of 4, accessed as ``y[0:4]``.
    """

    nsdfg = transformation.PatternNode(nodes.NestedSDFG)

    @staticmethod
    def annotates_memlets():
        return True

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.nsdfg)]

    @staticmethod
    def _non_dataflow_reads(nsdfg: SDFG) -> Iterable[Memlet]:
        """
        Every read an SDFG performs outside of dataflow: on its interstate
        edges, and in the conditions and loop statements of its control flow
        regions.

        The two carry the same reads in different places depending on how the
        SDFG was built. ``if select[i, j]`` becomes an interstate edge condition
        when control flow is expressed with edges, and a
        :class:`~dace.sdfg.state.ConditionalBlock` branch condition when it is
        expressed with regions -- so looking only at interstate edges misses the
        read entirely for the latter, and the access is not refined.

        :param nsdfg: The nested SDFG to scan.
        :return: The memlets read, in no particular order.
        """
        from dace.sdfg.sdfg import memlets_in_ast

        for edge in nsdfg.all_interstate_edges():
            yield from edge.data.get_read_memlets(nsdfg.arrays)

        for code_block in RefineNestedAccess._region_code_blocks(nsdfg):
            for node in code_block.code:
                yield from memlets_in_ast(node, nsdfg.arrays)

    @staticmethod
    def _region_code_blocks(nsdfg: SDFG) -> Iterable[CodeBlock]:
        """
        The code a control flow region evaluates outside of dataflow: a
        conditional's branch conditions, and a loop's condition, initializer and
        update. Anything found here is refined alongside interstate edges.

        :param nsdfg: The nested SDFG to scan.
        :return: The code blocks, in no particular order.
        """
        from dace.sdfg.state import ConditionalBlock

        for block in nsdfg.all_control_flow_blocks():
            if isinstance(block, ConditionalBlock):
                yield from (condition for condition, _ in block.branches if condition is not None)
            elif isinstance(block, LoopRegion):
                yield from (
                    code
                    for code in (block.loop_condition, block.init_statement, block.update_statement)
                    if code is not None
                )

    @staticmethod
    def _candidates(
        state: SDFGState, nsdfg: nodes.NestedSDFG
    ) -> tuple[dict[str, tuple[Memlet, set[int]]], dict[str, tuple[Memlet, set[int]]]]:
        in_candidates: dict[str, tuple[Memlet, SDFGState, set[int]]] = {}
        out_candidates: dict[str, tuple[Memlet, SDFGState, set[int]]] = {}
        ignore = set()
        # Every state, including those inside control flow regions: a map body a
        # frontend emitted may hold nothing but a ConditionalBlock, and looking
        # only at the top level finds no accesses to refine there at all.
        for nstate in nsdfg.sdfg.all_states():
            for dnode in nstate.data_nodes():
                if nsdfg.sdfg.arrays[dnode.data].transient:
                    continue

                # For now we only detect one element
                read_set, write_set = nstate.read_and_write_sets()
                for e in nstate.in_edges(dnode):
                    if e.data.data not in write_set:
                        # Skip data which is not in the read and write set of the state -> there also won't be a
                        # connector
                        continue
                    # If more than one unique element detected, remove from
                    # candidates
                    if e.data.data in out_candidates:
                        memlet, ns, indices = out_candidates[e.data.data]
                        # Try to find dimensions in which there is a mismatch
                        # and remove them from list
                        for i, (s1, s2) in enumerate(zip(e.data.subset, memlet.subset)):
                            if s1 != s2 and i in indices:
                                indices.remove(i)
                        if len(indices) == 0:
                            ignore.add(e.data.data)
                        out_candidates[e.data.data] = (memlet, ns, indices)
                        continue
                    out_candidates[e.data.data] = (e.data, nstate, set(range(len(e.data.subset))))
                for e in nstate.out_edges(dnode):
                    if e.data.data not in read_set:
                        # Skip data which is not in the read and write set of the state -> there also won't be a
                        # connector
                        continue
                    # If more than one unique element detected, remove from
                    # candidates
                    if e.data.data in in_candidates:
                        memlet, ns, indices = in_candidates[e.data.data]
                        # Try to find dimensions in which there is a mismatch
                        # and remove them from list
                        for i, (s1, s2) in enumerate(zip(e.data.subset, memlet.subset)):
                            if s1 != s2 and i in indices:
                                indices.remove(i)
                        if len(indices) == 0:
                            ignore.add(e.data.data)
                        in_candidates[e.data.data] = (memlet, ns, indices)
                        continue
                    in_candidates[e.data.data] = (e.data, nstate, set(range(len(e.data.subset))))

        # Check read memlets outside of dataflow for candidates: interstate
        # edges, and the conditions of control flow regions. A frontend that
        # emits explicit control flow puts 'if select[i, j]' on a
        # ConditionalBlock rather than an interstate edge, and the read is just
        # as real either way.
        for m in RefineNestedAccess._non_dataflow_reads(nsdfg.sdfg):
            # If more than one unique element detected, remove from candidates
            if m.data in in_candidates:
                memlet, ns, indices = in_candidates[m.data]
                # Try to find dimensions in which there is a mismatch and remove them from list
                for i, (s1, s2) in enumerate(zip(m.subset, memlet.subset)):
                    if s1 != s2 and i in indices:
                        indices.remove(i)
                if len(indices) == 0:
                    ignore.add(m.data)
                in_candidates[m.data] = (memlet, ns, indices)
                continue
            in_candidates[m.data] = (m, None, set(range(len(m.subset))))

        # Check in/out candidates
        for cand in in_candidates.keys() & out_candidates.keys():
            s1, nstate1, ind1 = in_candidates[cand]
            s2, nstate2, ind2 = out_candidates[cand]
            indices = ind1 & ind2
            if any(s1.subset[ind] != s2.subset[ind] for ind in indices):
                ignore.add(cand)
            in_candidates[cand] = (s1, nstate1, indices)
            out_candidates[cand] = (s2, nstate2, indices)

        # Ensure minimum elements of candidates do not begin with zero
        def _check_cand(candidates, outer_edges):
            for cname, (cand, nstate, indices) in candidates.items():
                if all(me == 0 for i, me in enumerate(cand.subset.min_element()) if i in indices):
                    ignore.add(cname)
                    continue

                # Ensure outer memlets begin with 0
                try:
                    outer_edge = next(iter(outer_edges(nsdfg, cname)))
                except StopIteration:  # Connector does not exist on this side
                    ignore.add(cname)
                    continue
                if any(me != 0 for i, me in enumerate(outer_edge.data.subset.min_element()) if i in indices):
                    ignore.add(cname)
                    continue

                # Check w.r.t. loops
                if nstate is not None and len(nstate.ranges) > 0:
                    # Re-annotate loop ranges, in case someone changed them
                    # TODO: Move out of here!
                    for ns in nsdfg.sdfg.all_states():
                        ns.ranges = {}
                    from dace.sdfg.propagation import _annotate_loop_ranges

                    _annotate_loop_ranges(nsdfg.sdfg, [])

                    memlet = propagation.propagate_subset(
                        [cand],
                        nsdfg.sdfg.arrays[cname],
                        sorted(nstate.ranges.keys()),
                        subsets.Range([v.ndrange()[0] for _, v in sorted(nstate.ranges.items())]),
                    )
                    if all(me == 0 for i, me in enumerate(memlet.subset.min_element()) if i in indices):
                        ignore.add(cname)
                        continue

                    # Modify memlet to propagated one
                    candidates[cname] = (memlet, nstate, indices)
                else:
                    memlet = cand

                # If there are any symbols here that are not defined
                # in "defined_symbols"
                missing_symbols = memlet.get_free_symbols_by_indices(list(indices), list(indices)) - set(
                    nsdfg.symbol_mapping.keys()
                )
                if missing_symbols:
                    ignore.add(cname)
                    continue

        _check_cand(in_candidates, state.in_edges_by_connector)
        _check_cand(out_candidates, state.out_edges_by_connector)

        # Return result, filtering out the states
        return (
            {k: (dc(v), ind) for k, (v, _, ind) in in_candidates.items() if k not in ignore},
            {k: (dc(v), ind) for k, (v, _, ind) in out_candidates.items() if k not in ignore},
        )

    def can_be_applied(self, graph: SDFGState, expr_index: int, sdfg: SDFG, permissive: bool = False):
        return False

    def apply(self, state: SDFGState, sdfg: SDFG):
        nsdfg_node: nodes.NestedSDFG = self.nsdfg
        nsdfg: SDFG = nsdfg_node.sdfg
        torefine_in, torefine_out = RefineNestedAccess._candidates(state, nsdfg_node)

        refined = set()

        def _offset_refine(
            torefine: dict[str, tuple[Memlet, set[int]]],
            outer_edges: Callable[[nodes.NestedSDFG, str], Iterable[MultiConnectorEdge[Memlet]]],
        ):
            # Offset memlets inside negatively by "refine", modify outer
            # memlets to be "refine"
            for aname, (refine, indices) in torefine.items():
                try:
                    outer_edge = next(iter(outer_edges(nsdfg_node, aname)))
                except StopIteration:
                    continue
                new_memlet = helpers.unsqueeze_memlet(refine, outer_edge.data)
                outer_edge.data.subset = subsets.Range(
                    [
                        ns if i in indices else os
                        for i, (os, ns) in enumerate(zip(outer_edge.data.subset, new_memlet.subset))
                    ]
                )
                if aname in refined:
                    continue
                # Refine internal memlets
                for nstate in nsdfg.all_states():
                    for e in nstate.edges():
                        if e.data.data == aname:
                            e.data.subset.offset(refine.subset, True, indices)
                # Refine accesses in interstate edges
                refiner = ASTRefiner(aname, refine.subset, nsdfg, indices)
                for isedge in nsdfg.all_interstate_edges():
                    for k, v in isedge.data.assignments.items():
                        vast = ast.parse(v)
                        refiner.visit(vast)
                        isedge.data.assignments[k] = astutils.unparse(vast)
                    if isedge.data.condition.language is dtypes.Language.Python:
                        for i, stmt in enumerate(isedge.data.condition.code):
                            isedge.data.condition.code[i] = refiner.visit(stmt)
                    else:
                        raise NotImplementedError
                # Refine accesses in control flow region conditions and loop
                # statements. These read the container exactly as an interstate
                # edge condition does, so leaving them alone would narrow the
                # outer memlet while the inner code kept the old indices.
                for code_block in RefineNestedAccess._region_code_blocks(nsdfg):
                    if code_block.language is not dtypes.Language.Python:
                        raise NotImplementedError
                    for i, stmt in enumerate(code_block.code):
                        code_block.code[i] = refiner.visit(stmt)
                refined.add(aname)

        # Proceed symmetrically on incoming and outgoing edges
        _offset_refine(torefine_in, state.in_edges_by_connector)
        _offset_refine(torefine_out, state.out_edges_by_connector)

        # Propagate the State Memlets
        propagation.propagate_memlets_state(sdfg, state)


@make_properties
@transformation.explicit_cf_compatible
class NestSDFG(transformation.MultiStateTransformation):
    """Implements SDFG Nesting, taking an SDFG as an input and creating a
    nested SDFG node from it."""

    promote_global_trans = Property(
        dtype=bool, default=False, category="Memory", desc="Promotes transients to be allocated once"
    )

    @staticmethod
    def annotates_memlets():
        return True

    @classmethod
    def expressions(cls):
        # Matches anything
        return [nx.DiGraph()]

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        return True

    def apply(self, _, sdfg: SDFG) -> nodes.NestedSDFG:
        outer_sdfg = sdfg
        nested_sdfg = dc(sdfg)

        outer_sdfg.arrays.clear()
        outer_sdfg.remove_nodes_from(outer_sdfg.nodes())

        inputs = {}
        outputs = {}
        transients = {}

        for state in nested_sdfg.states():
            #  Input and output nodes are added as input and output nodes of the nested SDFG
            for node in state.nodes():
                if isinstance(node, nodes.AccessNode) and not node.desc(nested_sdfg).transient:
                    if state.out_degree(node) > 0:  # input node
                        arrname = node.data
                        arrname_nested = f"__{arrname}_in"
                        if arrname not in inputs:
                            arrobj = nested_sdfg.arrays[arrname]
                            outer_sdfg.arrays[arrname] = dc(arrobj)
                            nested_sdfg.arrays[arrname_nested] = dc(arrobj)
                            inputs[arrname] = arrname_nested
                        node_data_name = arrname_nested
                    if state.in_degree(node) > 0:  # output node
                        arrname = node.data
                        arrname_nested = f"__{arrname}_out"
                        if arrname not in outputs:
                            arrobj = nested_sdfg.arrays[arrname]
                            if arrname not in inputs:
                                outer_sdfg.arrays[arrname] = dc(arrobj)
                            nested_sdfg.arrays[arrname_nested] = dc(arrobj)
                            outputs[arrname] = arrname_nested
                        node_data_name = arrname_nested
                    node.data = node_data_name

            if self.promote_global_trans:
                scope_dict = state.scope_dict()
                for node in state.nodes():
                    if (
                        isinstance(node, nodes.AccessNode)
                        and node.desc(nested_sdfg).transient
                        and not isinstance(node.desc(nested_sdfg), data.View)
                    ):
                        nodedesc = node.desc(nested_sdfg)

                        # If this transient has a symbolic shape, and if any symbol is in in the "ranges"
                        # of the state then substitute it with its max value (if it can be inferred).
                        # This is useful for the cases where the transient comes from a slice operation
                        # (e.g. array[:i] or array[i:]), and we are on devices that do not
                        # support dynamic memory allocation.

                        propagation.propagate_states(nested_sdfg)
                        overapprox_shape = []
                        if not isinstance(nodedesc, data.Scalar) and state.ranges:
                            for sz in nodedesc.shape:
                                newsz = sz

                                if symbolic.issymbolic(sz):
                                    for s in newsz.free_symbols:
                                        replacement_limit_value = None
                                        to_solve_limit_value = copy.deepcopy(s)
                                        replacement_initial_value = None

                                        to_solve_initial_value = copy.deepcopy(s)

                                        # We should detect the maximal size, therefore we consider the
                                        # state ranges, by looking both at the initial and the final value

                                        # Range Limit value
                                        while str(to_solve_limit_value) in state.ranges.keys():
                                            replacement_limit_value = state.ranges[str(to_solve_limit_value)][0][1] + 1

                                            to_solve_limit_value = replacement_limit_value

                                        # Range Initial value
                                        while str(to_solve_initial_value) in state.ranges.keys():
                                            replacement_initial_value = state.ranges[str(to_solve_initial_value)][0][0]
                                            to_solve_initial_value = replacement_initial_value

                                        if (
                                            replacement_initial_value is not None
                                            and replacement_limit_value is not None
                                        ):
                                            # We compute the shape by considering both the range initial and limit value

                                            # Note: here we are lenient. We can't evaluate the maximum of the two,
                                            # since we don't know the value of symbols, therefore we only take the one
                                            # that is positive

                                            newsz_limit = newsz.subs({s: replacement_limit_value})
                                            newsz_initial = newsz.subs({s: replacement_initial_value})

                                            if newsz_limit.is_negative or newsz_limit.is_zero:
                                                if newsz_initial.is_negative and newsz_initial.is_zero:
                                                    raise ValueError(
                                                        f"Can not over-approximate shape for transient{node.data}"
                                                    )
                                                newsz = newsz_initial
                                            else:
                                                newsz = newsz_limit
                                overapprox_shape.append(newsz)
                            nodedesc.shape = overapprox_shape
                            nodedesc.total_size = reduce(operator.mul, nodedesc.shape, 1)

                        arrname = node.data
                        if not scope_dict[node]:
                            arrname_nested = f"__{arrname}_out"
                            node.data = arrname_nested
                            if arrname not in transients:
                                arrobj = nested_sdfg.arrays[arrname]
                                outer_sdfg.arrays[arrname] = dc(arrobj)
                                nested_sdfg.arrays[arrname_nested] = arrobj
                                transients[arrname] = arrname_nested
                            if state.out_degree(node) > 0:
                                inputs[arrname] = arrname_nested
                            if state.in_degree(node) > 0:
                                outputs[arrname] = arrname_nested

        # Catch data containers that we didn't find on any access nodes, and add
        # them as inputs. This can happen when a scalar input is used on an
        # interstate edge, and thus doesn't appear in the dataflow.
        nested_data = set(itertools.chain(inputs.values(), outputs.values(), transients.values()))
        for arrname, desc in list(nested_sdfg.arrays.items()):
            if not desc.transient and arrname not in nested_data:
                arrname_nested = f"__{arrname}_in"
                outer_sdfg.arrays[arrname] = dc(desc)
                nested_sdfg.arrays[arrname_nested] = desc
                inputs[arrname] = arrname_nested

        # Purge the old descriptors
        for name in set(itertools.chain(inputs, outputs, transients)):
            del nested_sdfg.arrays[name]

        for newarrname in transients.values():
            nested_sdfg.arrays[newarrname].transient = False

        # Update memlets
        for state in nested_sdfg.states():
            for _, edge in enumerate(state.edges()):
                _, _, _, _, mem = edge
                src = state.memlet_path(edge)[0].src
                dst = state.memlet_path(edge)[-1].dst
                if isinstance(src, nodes.AccessNode):
                    if mem.data in inputs.keys() and src.data == inputs[mem.data]:
                        mem.data = inputs[mem.data]
                    elif mem.data in outputs.keys() and (
                        src.data == outputs[mem.data]
                        or (isinstance(dst, nodes.AccessNode) and dst.data == outputs[mem.data])
                    ):
                        mem.data = outputs[mem.data]
                elif isinstance(dst, nodes.AccessNode) and mem.data in outputs.keys() and dst.data == outputs[mem.data]:
                    mem.data = outputs[mem.data]
        outer_state = outer_sdfg.add_state(outer_sdfg.label)

        # Clean up any remaining mentions of input/output nodes in the nested SDFG
        for before, after in inputs.items():
            nested_sdfg.replace(before, after)

        for before, after in outputs.items():
            nested_sdfg.replace(before, after)

        # Remove from the parent SDFG the symbols that are defined in the nested one
        defined_syms = set()

        defined_syms.update(nested_sdfg.arrays.keys())

        for e in nested_sdfg.edges():
            defined_syms |= set(e.data.new_symbols(sdfg, {}).keys())
        for blk in nested_sdfg.all_control_flow_blocks():
            if isinstance(blk, LoopRegion):
                defined_syms |= set(blk.new_symbols({}).keys())

        defined_syms |= set(nested_sdfg.constants.keys())

        for s in defined_syms:
            type = outer_sdfg.symbols.pop(s, None)
            if type is not None:
                # update or add the symbol in the nested sdfg
                nested_sdfg.symbols[s] = type

        # Add the nested SDFG to the parent state and connect it
        nested_node = outer_state.add_nested_sdfg(nested_sdfg, set(inputs.values()), set(outputs.values()))

        for key, val in inputs.items():
            arrnode = outer_state.add_read(key)
            outer_state.add_edge(
                arrnode, None, nested_node, val, memlet.Memlet.from_array(key, arrnode.desc(outer_sdfg))
            )
        for key, val in outputs.items():
            arrnode = outer_state.add_write(key)
            outer_state.add_edge(
                nested_node, val, arrnode, None, memlet.Memlet.from_array(key, arrnode.desc(outer_sdfg))
            )

        dealias.integrate_nested_sdfg(nested_sdfg)
        return nested_node
