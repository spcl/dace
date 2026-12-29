# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""
Class for defining the reversal of pure SDFG nodes: AccessNode, Tasklet, MapEntry/Exit, NestedSDFG
Each method should return a tuple (reversed_node, BackwardResult)
"""

import ast
import collections
import copy
import numbers
from typing import TYPE_CHECKING

import astunparse
import sympy as sp
from ordered_set import OrderedSet

# DaCe imports
import dace
import dace.autodiff.utils as ad_utils
import dace.sdfg.nodes as nodes
from dace import dtypes

# Autodiff imports
from dace.autodiff.base_abc import AutoDiffException, BackwardResult
from dace.data import Reference, Structure, View
from dace.sdfg import SDFGState
from dace.sdfg import utils as sdutil

if TYPE_CHECKING:
    from dace.autodiff.backward_pass_generator import BackwardPassGenerator


def rebind_view(forward: dace.SDFG, backward: dace.SDFG, name: str) -> str:
    """Make every read of the View ``name`` in ``backward`` view the same data, through the same memlet, as it does in
    ``forward``.

    :returns: The name of the viewed data, which ``backward`` then takes as an input.
    """
    edge, origin = next(
        (sdutil.get_view_edge(state, n), sdutil.get_view_node(state, n))
        for state in forward.states()
        for n in state.data_nodes()
        if n.data == name
    )
    if isinstance(forward.arrays[origin.data], View):
        raise AutoDiffException(f"View '{name}' views another View '{origin.data}', which is not yet supported")
    backward.arrays[name] = copy.deepcopy(forward.arrays[name])
    if origin.data not in backward.arrays:
        backward.add_datadesc(origin.data, copy.deepcopy(forward.arrays[origin.data]))
    for state in backward.states():
        for read in [n for n in state.data_nodes() if n.data == name and state.in_degree(n) == 0]:
            read.add_in_connector("views", force=True)
            state.add_edge(state.add_read(origin.data), None, read, "views", copy.deepcopy(edge.data))
    return origin.data


class DaceNodeBackwardImplementations:
    def __init__(self, backward_pass_generator: "BackwardPassGenerator"):
        self.bwd_engine = backward_pass_generator
        # Keyed by exact node type, as the getattr-on-a-built-name dispatch it replaces was: a
        # subclass never resolved to its base's rule either.
        self.reverse_dispatch = {
            nodes.NestedSDFG: self._reverse_NestedSDFG,
            nodes.AccessNode: self._reverse_AccessNode,
            nodes.MapEntry: self._reverse_MapEntry,
            nodes.MapExit: self._reverse_MapExit,
            nodes.Tasklet: self._reverse_Tasklet,
        }

    def _reverse_NestedSDFG(
        self,
        forward_state: SDFGState,
        backward_state: SDFGState,
        node: nodes.NestedSDFG,
        given_gradients: list[str],
        required_gradients: list[str],
    ) -> tuple[nodes.Node, BackwardResult]:
        reverse_nsdfg = dace.SDFG(node.sdfg.name + "_backward")

        gen = self.bwd_engine.create_child_generator(
            sdfg=node.sdfg,
            given_gradients=given_gradients,
            required_gradients=required_gradients,
            backward_sdfg=reverse_nsdfg,
        )
        backward_result, _, backward_input_arrays = gen.backward()

        # we need to defer add edges until after the arrays have been added because creation of the nested
        # sdfg fails otherwise
        deferred_edges = []

        inputs: OrderedSet[str] = OrderedSet(backward_result.given_grad_names[name] for name in sorted(given_gradients))
        # loop through the arrays that we need from the forward pass
        for name, desc in sorted(backward_input_arrays.items()):
            # Existing inputs and outputs can be read through the parent SDFG.
            internal = name not in node.in_connectors and name not in node.out_connectors
            if internal and isinstance(node.sdfg.arrays[name], View):
                # A View (an inlined expansion's reshape of a sliced operand) holds no value of its own: the backward
                # SDFG views the same data, which is handed to it in the View's place
                name = rebind_view(node.sdfg, reverse_nsdfg, name)
                internal = name not in node.in_connectors and name not in node.out_connectors
            if name in inputs:
                # Already handed over, as the data another View views
                continue
            if internal:
                # Expose an internal intermediate to the backward pass.
                # 1) add it to the current SDFG, and to self.bwd_engine.backward_input_arrays
                # 2) add an out connector to the forward nested SDFG, add a write node to the current state, and an edge
                #    from the output to there
                # 3) add a read node to the backward state, and an edge into it

                desc = node.sdfg.arrays[name]

                # if the original view node is in the in-connector, no need to connect it, continue
                # if forwarded_name in node.in_connectors:
                #     continue

                # (1)
                new_name = dace.utils.find_new_name(name + "_forwarded", self.bwd_engine.sdfg.arrays)
                if new_name in self.bwd_engine.sdfg.arrays or new_name in self.bwd_engine.backward_input_arrays:
                    raise AutoDiffException(f"Attempted to create array with name '{new_name}', but it already existed")

                self.bwd_engine.sdfg.add_datadesc(new_name, copy.deepcopy(desc))
                self.bwd_engine.backward_input_arrays[new_name] = copy.deepcopy(desc)

                if self.bwd_engine.separate_sdfgs:
                    to_add = copy.deepcopy(desc)
                    to_add.transient = False
                    self.bwd_engine.backward_sdfg.add_datadesc(new_name, to_add)

                # (2)
                node.sdfg.arrays[name].transient = False
                added = node.add_out_connector(name, force=True)
                assert added
                write = forward_state.add_write(new_name)
                forward_state.add_edge(node, name, write, None, self.bwd_engine.sdfg.make_array_memlet(new_name))

                # (3)
                read = backward_state.add_read(new_name)
                deferred_edges.append(
                    dict(
                        u=read,
                        u_connector=None,
                        v_connector=name,
                        memlet=self.bwd_engine.backward_sdfg.make_array_memlet(new_name),
                    )
                )
            inputs.add(name)

        # Some required-gradient inputs are non-differentiable (e.g. the integer
        # "split" lengths input of an ONNX Split, or other index/shape inputs) and
        # therefore have no gradient produced by the child backward pass. Skip those
        # rather than raising a KeyError.
        outputs: OrderedSet[str] = OrderedSet(
            backward_result.required_grad_names[name]
            for name in sorted(required_gradients)
            if name in backward_result.required_grad_names
        )

        for inp in inputs:
            if inp in reverse_nsdfg.arrays:
                reverse_nsdfg.arrays[inp].transient = False
        for outp in outputs:
            if outp in reverse_nsdfg.arrays:
                reverse_nsdfg.arrays[outp].transient = False
        # Create the sdfg and return it
        nsdfg = backward_state.add_nested_sdfg(
            reverse_nsdfg,
            inputs=sorted(inputs),
            outputs=sorted(outputs),
            # Rebound below for every connector that names a symbol; identity is right for the rest,
            # the backward SDFG being built from this SDFG's own descriptors.
            symbol_mapping=ad_utils.backward_symbol_mapping(reverse_nsdfg, backward_state),
            # The backward map around the node is not connected yet, so its parameters have no type there
            defined_symbols={**backward_state.defined_symbols(), **node.sdfg.symbols},
        )

        # If any input connectors point to symbols
        for conn in nsdfg.in_connectors.keys():
            if conn in nsdfg.sdfg.symbols:
                # We need to add a new symbol and create a mapping
                new_symbol = dace.utils.find_new_name(conn, nsdfg.sdfg.symbols)
                nsdfg.sdfg.add_symbol(new_symbol, nsdfg.sdfg.symbols[conn])
                nsdfg.sdfg.replace(conn, new_symbol)
                nsdfg.symbol_mapping[new_symbol] = conn
                # Remove it from the symbol mapping too
                if conn in nsdfg.symbol_mapping:
                    del nsdfg.symbol_mapping[conn]
        for edge_args in deferred_edges:
            edge_args["v"] = nsdfg
            backward_state.add_edge(**edge_args)

        return nsdfg, BackwardResult(
            required_grad_names=backward_result.required_grad_names, given_grad_names=backward_result.given_grad_names
        )

    def _reverse_AccessNode(
        self,
        forward_state: SDFGState,
        backward_state: SDFGState,
        node: nodes.AccessNode,
        given_gradients: list[str],
        required_gradients: list[str],
    ) -> tuple[nodes.Node, BackwardResult]:

        desc = self.bwd_engine.sdfg.arrays[node.data]
        if isinstance(desc, Reference):
            raise AutoDiffException(f"AccessNode '{node.data}' points to a Reference, which is not yet supported")
        if isinstance(desc, Structure):
            raise AutoDiffException(f"AccessNode '{node.data}' points to a Structure, which is not yet supported")

        rev = nodes.AccessNode(self.bwd_engine.array_grad_name(node.data))
        # We want all gradient arrays to be initialized to zero
        # This is important for correct gradient accumulation
        rev.setzero = True
        backward_state.add_node(rev)
        required_grad_names = {None: None}
        given_grad_names = {None: None}

        if "views" in node.in_connectors:
            required_grad_names = {"views": "views"}
        if "views" in node.out_connectors:
            given_grad_names = {"views": "views"}

        return rev, BackwardResult(required_grad_names=required_grad_names, given_grad_names=given_grad_names)

    def _reverse_MapEntry(
        self,
        forward_state: SDFGState,
        backward_state: SDFGState,
        node: nodes.MapEntry,
        given_gradients: list[str],
        required_gradients: list[str],
    ) -> tuple[nodes.Node, BackwardResult]:

        rev = nodes.MapExit(self.bwd_engine.reverse_map[node.map])
        return self._add_reverse_map_node(backward_state, rev, given_gradients, required_gradients)

    def _reverse_MapExit(
        self,
        forward_state: SDFGState,
        backward_state: SDFGState,
        node: nodes.MapExit,
        given_gradients: list[str],
        required_gradients: list[str],
    ):
        self.bwd_engine.reverse_map[node.map] = copy.deepcopy(node.map)
        rev = nodes.MapEntry(self.bwd_engine.reverse_map[node.map])
        return self._add_reverse_map_node(backward_state, rev, given_gradients, required_gradients)

    @staticmethod
    def _add_reverse_map_node(
        backward_state: SDFGState,
        rev: nodes.MapEntry | nodes.MapExit,
        given_gradients: list[str],
        required_gradients: list[str],
    ) -> tuple[nodes.Node, BackwardResult]:
        """Both ends of the reversed map carry only connectors on differentiated paths."""
        result = BackwardResult(
            required_grad_names={n: ad_utils.invert_map_connector(n) for n in required_gradients},
            given_grad_names={n: ad_utils.invert_map_connector(n) for n in given_gradients},
        )
        for conn in sorted(result.given_grad_names.values()):
            added = rev.add_in_connector(conn)
            assert added
        for conn in sorted(result.required_grad_names.values()):
            added = rev.add_out_connector(conn)
            assert added
        backward_state.add_node(rev)
        return rev, result

    def _reverse_Tasklet(
        self,
        state: SDFGState,
        backward_state: SDFGState,
        tasklet: nodes.Tasklet,
        given_gradients: list[str],
        required_gradients: list[str],
    ) -> tuple[nodes.Node, BackwardResult]:
        if tasklet.language is not dtypes.Language.Python:
            raise AutoDiffException(f"Expected tasklet with language Python, got language {tasklet.language}")

        # tasklets should have scalar inputs (can be relaxed)
        for _, _, _, _, memlet in state.in_edges(tasklet):
            if memlet.data is not None:
                try:
                    ad_utils.is_int_eq_value(memlet.subset.num_elements(), 1)
                except AutoDiffException as e:
                    raise AutoDiffException(
                        "Autodiff only supported for tasklets with scalar inputs and outputs"
                    ) from e

        for _, _, _, _, memlet in state.out_edges(tasklet):
            if memlet.data is not None:
                try:
                    ad_utils.is_int_eq_value(memlet.subset.num_elements(), 1)
                except AutoDiffException as e:
                    raise AutoDiffException(
                        "Autodiff only supported for tasklets with scalar inputs and outputs"
                    ) from e

        code_str = tasklet.code.as_string

        # check if this is a conditional tasklet
        if self.bwd_engine._conditional_tasklet(tasklet):
            # we want to extract the if and else expressions and pass them to sympy
            if_expression, else_expression, conditional = ad_utils.extract_conditional_expressions(tasklet)

            if_code, if_rev_inputs, if_rev_outputs, if_result = self._differentiate_code_symbolically(
                self.bwd_engine.sdfg, if_expression, state, tasklet, given_gradients, required_gradients
            )

            if else_expression:
                else_code, else_rev_inputs, else_rev_outputs, else_result = self._differentiate_code_symbolically(
                    self.bwd_engine.sdfg, else_expression, state, tasklet, given_gradients, required_gradients
                )
                assert else_rev_inputs == if_rev_inputs
                assert if_rev_outputs == else_rev_outputs
                assert else_result == if_result

            # prepare the tasklet code depending on the conditional type
            # add the same conditional to the if_code
            # first, add indentation
            if_code = if_code.replace("\n", "\n\t")
            if_code = f"if {conditional}:\n{if_code}"

            # add the conditional to the in connectors
            if_rev_inputs.add(conditional)
            joint_code = if_code

            if ":" not in code_str:
                # only an if in the original code
                assert else_expression
                else_code = else_code.replace("\n", "\n\t")
                else_code = f"else:\n{else_code}"
                joint_code = f"{if_code}\n{else_code}"

            # in case there are no out_connectors, we will zero out the assigned-to AccessNode
            if len(if_rev_outputs) == 0:
                if_rev_outputs = {"__zero_out_conn__"}

            rev = nodes.Tasklet(
                "_" + tasklet.label + "_reverse_",
                inputs=if_rev_inputs,
                outputs=if_rev_outputs,
                code=joint_code,
                debuginfo=tasklet.debuginfo,
            )

            result = if_result
        else:
            code, rev_inputs, rev_outputs, result = self._differentiate_code_symbolically(
                self.bwd_engine.sdfg, code_str, state, tasklet, given_gradients, required_gradients
            )
            rev = nodes.Tasklet(
                "_" + tasklet.label + "_reverse_",
                inputs=rev_inputs,
                outputs=rev_outputs,
                code=code,
                debuginfo=tasklet.debuginfo,
            )
            backward_state.add_node(rev)
        return rev, result

    def _differentiate_code_symbolically(
        self,
        sdfg: dace.SDFG,
        code_str: str,
        forward_state: SDFGState,
        tasklet: nodes.Tasklet,
        given_gradients: list[str],
        required_gradients: list[str],
    ):
        """Performs symbolic differentiation on tasklet code to generate the backward-pass tasklet.

        This method uses SymPy to symbolically differentiate expressions in a tasklet's code,
        applying the chain rule to compute gradients with respect to input variables.

        :param sdfg: The parent SDFG containing the tasklet.
        :param code_str: Code string from the tasklet to differentiate.
        :param forward_state: The SDFGState containing the forward tasklet.
        :param tasklet: The forward tasklet node being differentiated.
        :param given_gradients: List of output connector names for which gradients are provided (∂L/∂output).
        :param required_gradients: List of input connector names for which gradients must be computed (∂L/∂input).
        :return: A 4-tuple containing (code, rev_inputs, rev_outputs, result) where code is the generated
                 Python code for the backward tasklet, rev_inputs is the set of input connector names,
                 rev_outputs is the set of output connector names, and result is the BackwardResult mapping.
        :raises AutoDiffException: If symbolic differentiation fails (e.g., non-differentiable operations,
                                   unexpected graph structure, missing input edges).

        .. note::
            - Uses SymPy's symbolic differentiation and common subexpression elimination (CSE)
            - Supports indexed array accesses (e.g., A[i, j]) via IndexedBase
            - Handles constant assignments by zeroing gradients
            - Gradient names are generated with "_gradient" suffix to avoid conflicts
            - SDFG-level symbols are excluded from backward tasklet inputs
            - Type casting ensures gradient types match forward pass data types
            - Applies chain rule: ∂L/∂input = ∂L/∂output * (∂output/∂input)

        Example::

            Forward tasklet: ``y = x * x + 2 * x``
            Given gradient: dy (∂L/∂y)
            Required gradient: dx (∂L/∂x)
            Generated code: ``dx_gradient = dy_gradient * (2*x + 2)``
        """
        # The code may also read the variables of the loops around the state, which the backward loops define too
        symbols = {
            name: dtype for name, dtype in forward_state.symbols_defined_at_state().items() if name not in sdfg.arrays
        }
        connector_dtypes = {
            edge.dst_conn: sdfg.arrays[edge.data.data].dtype
            for edge in forward_state.in_edges(tasklet)
            if edge.dst_conn and edge.data.data and edge.data.data in sdfg.arrays
        }
        output_exprs, indexed_objects_map = ad_utils.code_to_exprs(
            code_str, tasklet, symbols, connector_dtypes=connector_dtypes
        )

        # for each output that an input is used in, there will be an entry for the expression of the
        # grad in this list in the final code snippet. When we generate the final code for the
        # reverse tasklet, we need to add them all up.
        rev_code = collections.defaultdict(list)

        # the outputs of the reversed nodes are the grads of inputs of the original node
        rev_outputs = set()
        rev_inputs = set()

        result = BackwardResult(required_grad_names={}, given_grad_names={})

        # symbol generator to use for CSE
        symbol_generator = sp.numbered_symbols()

        code = ""

        for output_conn in sorted(given_gradients):
            # special case for conditional tasklets with constant assignment
            if len(required_gradients) == 0:
                # for this we need to assing a zero to the gradient output
                # pick a name for the input gradient
                rev_input_grad_name = dace.utils.find_new_name(output_conn + "_gradient", rev_inputs)
                result.given_grad_names[output_conn] = rev_input_grad_name

                # zero out the gradient
                code = "\n__zero_out_conn__ = 0.0"
                rev_outputs = {}
                rev_inputs = {rev_input_grad_name}

            # for each output_conn...
            for inp in sorted(required_gradients):
                # ...add the code to generate {inp}_grad

                if inp not in result.required_grad_names:
                    # pick a name for the gradient
                    rev_output_grad_name = dace.utils.find_new_name(inp + "_gradient", rev_outputs)
                    result.required_grad_names[inp] = rev_output_grad_name
                    rev_outputs.add(rev_output_grad_name)
                else:
                    rev_output_grad_name = result.required_grad_names[inp]

                output_expr = output_exprs[output_conn]
                # if the expression is a constant assignment, we need to cast the float to the sympy equivalent
                if isinstance(output_expr, numbers.Real):
                    output_expr = sp.Float(output_expr)

                # Differentiate against the occurrence in the expression. A connector absent from it gets
                # a fresh symbol, where zero is the right answer.
                indices = indexed_objects_map.get(inp)
                if indices is None:
                    occurrences = [s for s in output_expr.free_symbols if str(s) == inp]
                else:
                    occurrences = [
                        a
                        for a in output_expr.atoms(sp.Indexed)
                        if str(a.base) == inp and tuple(str(i) for i in a.indices) == tuple(indices)
                    ]
                inp_expr = min(occurrences, key=str) if occurrences else ad_utils.connector_symbol(inp)

                # symbolically differentiate the output w.r.t inp
                diff_expr = output_expr.diff(inp_expr)

                if diff_expr.atoms(sp.Derivative):
                    # the final result contains a call to sp.Derivative
                    raise AutoDiffException(f"Unable to symbolically differentiate expression: {diff_expr}")

                # do common subexpression elimination
                sub_expressions, diff_expr = sp.cse(diff_expr, symbols=symbol_generator)

                diff_expr = diff_expr[0]

                if output_conn not in result.given_grad_names:
                    # pick a name for the input gradient
                    rev_input_grad_name = dace.utils.find_new_name(output_conn + "_gradient", rev_inputs)
                    result.given_grad_names[output_conn] = rev_input_grad_name
                else:
                    rev_input_grad_name = result.given_grad_names[output_conn]

                input_symbols = diff_expr.free_symbols.union(
                    s for _, e in sub_expressions for s in e.free_symbols
                ).difference(e for e, _ in sub_expressions)

                string_symbols = {str(symb) for symb in input_symbols}

                # Symbols that the state sees are no inputs of the reverse tasklet
                string_symbols = string_symbols.difference(symbols)
                rev_inputs |= string_symbols | {rev_input_grad_name}

                diff_code_str = f"{rev_input_grad_name} * ({str(diff_expr)})"
                # small hack: our heaviside is lowercase
                diff_code_str = diff_code_str.replace("Heaviside", "heaviside")

                diff_code_str = astunparse.unparse(ad_utils.SympyCleaner().visit(ast.parse(diff_code_str)))

                sub_expression_code_strs = "\n".join(
                    f"{target} = {expression}" for target, expression in sub_expressions
                )

                # get the the final type of the gradient: this is just the type of the input connector we creating the
                # gradient for
                cands = list(forward_state.in_edges_by_connector(tasklet, inp))
                if len(cands) != 1:
                    raise AutoDiffException(
                        f"Unexpected graph structure, could not find input edge for connector {inp}"
                        f" on tasklet {tasklet}"
                    )

                converted_code = ad_utils.cast_consts_to_type(diff_code_str, sdfg.arrays[cands[0].data.data].dtype)
                converted_code = converted_code.replace("\n", " ")

                converted_sub_expressions = ad_utils.cast_consts_to_type(
                    sub_expression_code_strs, sdfg.arrays[cands[0].data.data].dtype
                )

                # If there is indirection in the input
                if inp in indexed_objects_map:
                    # We need to have indirection of the output container in the backward
                    output_code = rev_output_grad_name + "[" + " , ".join(indexed_objects_map[inp]) + "]"

                    # We also need to add the indices as connectors so that they are forwarded from the forward pass
                    for idx in indexed_objects_map[inp]:
                        if idx not in rev_inputs:
                            # This needs to be available in the forward pass in the first place
                            if idx not in tasklet.in_connectors:
                                raise AutoDiffException(
                                    f"Expected index {idx} to be an input connector of the tasklet {tasklet}, "
                                    f"but it is not. This is required for the backward pass to work correctly."
                                )
                            rev_inputs.add(idx)
                else:
                    output_code = rev_output_grad_name

                code += converted_sub_expressions + "\n"
                rev_code[output_code].append(converted_code)

        for output, exprs in sorted(rev_code.items()):
            code += "\n" + output + " = " + " + ".join(exprs)

        return code, rev_inputs, rev_outputs, result
