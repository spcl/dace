# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Inline multi-state SDFGs."""

import itertools
from copy import deepcopy as dc

from dace import Memlet, data, symbolic, utils
from dace.properties import make_properties
from dace.sdfg import SDFG, InterstateEdge, SDFGState, dealias, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.replace import rename_clashing_tasklet_connectors, replace_datadesc_names, replace_properties_dict
from dace.sdfg.state import LoopRegion, ReturnBlock
from dace.transformation import helpers, transformation
from dace.transformation.refusal import Refusal


@make_properties
class InlineMultistateSDFG(transformation.SingleStateTransformation):
    """
    Inlines a multi-state nested SDFG into a top-level SDFG. This only happens
    if the state has the nested SDFG node isolated (i.e., only containing it
    and input/output access nodes), and thus the state machines can be combined.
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
    def same_layout(outer_desc: data.Data, inner_desc: data.Data) -> bool:
        # Same shape, strides and offset
        return (
            outer_desc.shape == inner_desc.shape
            and outer_desc.strides == inner_desc.strides
            and list(outer_desc.offset) == list(inner_desc.offset)
        )

    def can_be_applied(self, state: SDFGState, expr_index, sdfg: SDFG, permissive=False):
        nested_sdfg = self.nested_sdfg
        if nested_sdfg.no_inline:
            return Refusal("The nested SDFG is marked as not to be inlined", nested_sdfg)

        # Not nested in scope
        if state.entry_node(nested_sdfg) is not None:
            return Refusal("The nested SDFG is inside a scope", nested_sdfg)

        # Must be
        # - connected to access nodes only
        # - read full subsets
        # - not use views inside
        for edge in state.in_edges(nested_sdfg):
            if edge.data.data is None:
                return Refusal("An edge into the nested SDFG carries no data", edge)

            if not isinstance(edge.src, nodes.AccessNode):
                return Refusal("An input of the nested SDFG does not come from an access node", edge)

            outer_desc = sdfg.arrays[edge.data.data]
            if isinstance(outer_desc, data.View):
                return Refusal("An input of the nested SDFG is a view", edge.data.data)

            # We can not compare shapes directly, we have to consider the symbol map
            #  for that. Clone the descriptor because the operation is inplace.
            inner_desc = nested_sdfg.sdfg.arrays[edge.dst_conn].clone()
            symbolic.safe_replace(nested_sdfg.symbol_mapping, lambda m: replace_properties_dict(inner_desc, m))
            if not self.same_layout(outer_desc, inner_desc):
                return Refusal(
                    "An input container has another shape, strides or offset inside the nested SDFG",
                    edge.data.data,
                    edge.dst_conn,
                )

        for edge in state.out_edges(nested_sdfg):
            if edge.data.data is None:
                return Refusal("An edge out of the nested SDFG carries no data", edge)

            if not isinstance(edge.dst, nodes.AccessNode):
                return Refusal("An output of the nested SDFG does not go to an access node", edge)

            outer_desc = sdfg.arrays[edge.data.data]
            if isinstance(outer_desc, data.View):
                return Refusal("An output of the nested SDFG is a view", edge.data.data)

            inner_desc = nested_sdfg.sdfg.arrays[edge.src_conn].clone()
            symbolic.safe_replace(nested_sdfg.symbol_mapping, lambda m: replace_properties_dict(inner_desc, m))
            if not self.same_layout(outer_desc, inner_desc):
                return Refusal(
                    "An output container has another shape, strides or offset inside the nested SDFG",
                    edge.data.data,
                    edge.src_conn,
                )

        if not helpers.isolate_nested_sdfg(state, nsdfg_node=nested_sdfg, test_if_applicable=True):
            return Refusal("The nested SDFG cannot be separated from the other nodes of its state", nested_sdfg)

        return True

    def apply(self, outer_state: SDFGState, sdfg: SDFG):
        nsdfg_node = self.nested_sdfg
        nsdfg: SDFG = nsdfg_node.sdfg

        # If the nested SDFG contains returns, ensure they are inlined first.
        has_return = False
        for blk in nsdfg.all_control_flow_blocks():
            if isinstance(blk, ReturnBlock):
                has_return = True
        if has_return:
            # Lowered returns end in `False` edges, which may lead to states that are now unreachable (e.g., the rest
            # of a loop body). Removing them turns every return into a sink, which is reconnected below.
            sdutil.inline_control_flow_regions(nsdfg, lower_returns=True, eliminate_dead_states=True)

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
        for nstate in nsdfg.states():
            for node in nstate.nodes():
                if isinstance(node, nodes.CodeNode):
                    node.environments |= nsdfg_node.environments

        # Symbols
        outer_symbols = {str(k): v for k, v in sdfg.symbols.items()}
        for ise in sdfg.all_interstate_edges():
            outer_symbols.update(ise.data.new_symbols(sdfg, outer_symbols))

        # Isolate the nested SDFG in a separate state.
        predecessor_state, nsdfg_state, successor_state = helpers.isolate_nested_sdfg(
            state=outer_state, nsdfg_node=nsdfg_node
        )

        # Find original source/destination edges (there is only one edge per
        # connector, according to match)
        inputs: dict[str, MultiConnectorEdge] = {}
        outputs: dict[str, MultiConnectorEdge] = {}
        input_set: dict[str, str] = {}
        output_set: dict[str, str] = {}
        for e in nsdfg_state.in_edges(nsdfg_node):
            inputs[e.dst_conn] = e
            input_set[e.data.data] = e.dst_conn
        for e in nsdfg_state.out_edges(nsdfg_node):
            outputs[e.src_conn] = e
            output_set[e.data.data] = e.src_conn

        inner_assignments = set()
        for e in nsdfg.all_interstate_edges():
            inner_assignments |= e.data.assignments.keys()
        for b in nsdfg.all_control_flow_blocks():
            if isinstance(b, LoopRegion) and b.loop_variable:
                inner_assignments.add(b.loop_variable)

        # Replace symbols using invocation symbol mapping
        # Two-step replacement (N -> __dacesym_N --> map[N]) to avoid clashes
        # A symbol the nested SDFG assigns is not substituted but assigned its mapped value on entry
        entry_assignments = {
            str(k): symbolic.symstr(v) for k, v in nsdfg_node.symbol_mapping.items() if str(k) in inner_assignments
        }
        symbol_mapping = {k: v for k, v in nsdfg_node.symbol_mapping.items() if str(k) not in entry_assignments}
        symbolic.safe_replace(symbol_mapping, nsdfg.replace_dict)

        # The replacement restates the descriptors of this SDFG and the symbol mappings of the nested SDFGs within,
        # but not the connector descriptors inside those. Symbol mapping entries that are not plain symbols (e.g.,
        # ``{'M': 20}``) are kept on the node rather than folded, so an inner nested SDFG connected to ``X[M, K]`` still
        # reads ``[M, K]`` while ``X`` became ``X[20, K]``. Integrating the nested SDFGs restates those connectors.
        dealias.integrate_nested_sdfgs_within(nsdfg)

        #######################################################
        # Collect and modify interstate edges as necessary

        outer_assignments = set()
        for e in sdfg.all_interstate_edges():
            outer_assignments |= e.data.assignments.keys()
        for b in sdfg.all_control_flow_blocks():
            # Skips the empty loop variable of a while loop
            if isinstance(b, LoopRegion) and b.loop_variable:
                outer_assignments.add(b.loop_variable)

        # Outer loop variables are taken names, declared as symbols or not
        allnames = set(outer_symbols.keys()) | set(sdfg.arrays.keys()) | outer_assignments
        assignments_to_replace = inner_assignments & (outer_assignments | allnames)
        sym_replacements: dict[str, str] = {}
        for assign in assignments_to_replace:
            newname = utils.find_new_name(assign, allnames)
            allnames.add(newname)
            outer_symbols[newname] = nsdfg.symbols.get(assign, None)
            sym_replacements[assign] = newname
        # The parent declares every symbol the body assigns with the body's type; left undeclared, codegen infers it
        # from the assigned expression and widens ``i = c ? 1 : i_in`` from ``int`` to ``int64_t``.
        for assign in sorted(inner_assignments):
            name = sym_replacements.get(assign, assign)
            if assign in nsdfg.symbols and name not in sdfg.symbols and name not in sdfg.arrays:
                sdfg.add_symbol(name, nsdfg.symbols[assign])
        nsdfg.replace_dict(sym_replacements)

        #######################################################
        # Collect and modify access nodes as necessary

        rename_clashing_tasklet_connectors(nsdfg, set(sdfg.arrays) | set(outer_symbols) | set(sdfg.constants))

        # Mapping from nested transient name to top-level name
        transients: dict[str, str] = {}

        # All transients become transients of the parent (if data already
        # exists, find new name)
        # New data names avoid the connector names of the code nodes of the parent and the nested SDFG
        taken = set(sdfg.arrays) | set(outer_symbols) | set(sdfg.constants)
        for block in itertools.chain(sdfg.states(), nsdfg.states()):
            for node in block.nodes():
                if isinstance(node, nodes.CodeNode) and not isinstance(node, (nodes.NestedSDFG, nodes.LibraryNode)):
                    taken.update(node.in_connectors, node.out_connectors)
        for nstate in nsdfg.states():
            for node in nstate.nodes():
                if isinstance(node, nodes.AccessNode):
                    datadesc = nsdfg.arrays[node.data]
                    if node.data not in transients and datadesc.transient:
                        new_name = node.data
                        if new_name in taken:
                            new_name = f"{nsdfg.label}_{node.data}"

                        name = sdfg.add_datadesc(new_name, datadesc, find_new_name=True)
                        transients[node.data] = name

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

        symbolic.safe_replace(repldict, lambda m: replace_datadesc_names(nsdfg, m), value_as_string=True)

        # Make unique names for all control-flow blocks
        node_names = {cfr.label for cfr in sdfg.all_control_flow_blocks(recursive=True)}
        for node in nsdfg.all_control_flow_blocks(recursive=True):
            if node.label in node_names:
                node_name = utils.find_new_name(node.label, node_names)
                node.label = node_name
            node_names.add(node.label)

        #######################################################
        # Add nested SDFG states into top-level SDFG

        outer_start_state = outer_state.parent_graph.start_block

        outer_state.parent_graph.add_nodes_from(nsdfg.nodes())
        for ise in nsdfg.edges():
            outer_state.parent_graph.add_edge(ise.src, ise.dst, ise.data)

        #######################################################
        # Reconnect inlined SDFG

        source = nsdfg.start_state
        sinks = nsdfg.sink_nodes()

        # Reconnect state machine
        for e in outer_state.parent_graph.in_edges(nsdfg_state):
            e.data.assignments.update({sym_replacements.get(k, k): v for k, v in entry_assignments.items()})
            outer_state.parent_graph.add_edge(e.src, source, e.data)
        for e in outer_state.parent_graph.out_edges(nsdfg_state):
            for sink in sinks:
                outer_state.parent_graph.add_edge(sink, e.dst, dc(e.data))
                # Redirect sink incoming edges with a `False` condition to e.dst (return statements)
                for e2 in outer_state.parent_graph.in_edges(sink):
                    if e2.data.condition_sympy() == False:
                        outer_state.parent_graph.add_edge(e2.src, e.dst, InterstateEdge())

        # Modify start state as necessary
        if outer_start_state is nsdfg_state:
            outer_state.parent_graph.start_block = outer_state.parent_graph.node_id(source)

        # Replace nested SDFG parents with new SDFG
        for nstate in nsdfg.states():
            nstate.sdfg = sdfg
            for node in nstate.nodes():
                if isinstance(node, nodes.NestedSDFG):
                    node.sdfg.parent_sdfg = sdfg
                    node.sdfg.parent_nsdfg_node = node

        #######################################################
        # Remove nested SDFG and state
        outer_state.parent_graph.remove_node(nsdfg_state)

        sdfg.reset_cfg_list()

        return nsdfg.nodes()
