# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Inline multi-state SDFGs."""

import itertools
from collections import Counter
from collections.abc import Iterable
from copy import deepcopy as dc
from typing import Any

import numpy as np
import sympy
from ordered_set import OrderedSet

from dace import data, dtypes, symbolic, utils
from dace.properties import CodeBlock, make_properties
from dace.sdfg import SDFG, InterstateEdge, SDFGState, dealias, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import Edge, MultiConnectorEdge
from dace.sdfg.replace import replace_datadesc_names, replace_dict, replace_properties_dict
from dace.sdfg.state import AbstractControlFlowRegion, ControlFlowBlock, LoopRegion, ReturnBlock, cfg_tree_list
from dace.sdfg.symbol_repo import move_scopes, scope_bound_names
from dace.sdfg.tasklet_utils import tasklet_replace_code, token_replace_dict
from dace.transformation import helpers, transformation


def _same_layout(outer_desc: data.Data, inner_desc: data.Data) -> bool:
    """Whether two descriptors carry the same shape, strides and offset.

    ``Scalar`` reports strides as a list and ``Array`` as a tuple, and ``same_value`` counts the
    sequence type -- so a ``Scalar`` facing a length-1 ``Array``, the ordinary nested-SDFG boundary,
    would refuse the inline over a container type. Compare by value. A connector keeping an offset of
    its own (one-based indices) addresses the container in another index space than the parent.
    """
    return (
        symbolic.same_value(tuple(outer_desc.shape), tuple(inner_desc.shape))
        and symbolic.same_value(tuple(outer_desc.strides), tuple(inner_desc.strides))
        and symbolic.same_value(tuple(outer_desc.offset), tuple(inner_desc.offset))
    )


def _trailing_returns(nsdfg: SDFG) -> list[ReturnBlock]:
    # A sink of the callee's own top-level graph that every path through its predecessors takes: control leaves the
    # callee there anyway. Behind a condition it is an early exit, the other edge the path that goes on.
    start = nsdfg.start_block
    return [
        blk
        for blk in nsdfg.nodes()
        if isinstance(blk, ReturnBlock)
        and nsdfg.out_degree(blk) == 0
        and blk is not start
        and all(e.data.is_unconditional() for e in nsdfg.in_edges(blk))
    ]


def listed_subtree(sdfg: SDFG) -> dict[AbstractControlFlowRegion, bool]:
    """``sdfg`` and every region below it in pre-order, each mapped to whether ``sdfg`` owns it directly.

    Read off the CFG list, which the graph operations keep in reset order: a subtree is one contiguous
    slice of it, and a region's parent is listed before it, so no state's dataflow has to be scanned for
    nested SDFGs and no ancestor chain has to be climbed.
    """
    cfg_list = cfg_tree_list(sdfg) or sdfg.cfg_list
    owned: dict[AbstractControlFlowRegion, bool] = {sdfg: True}
    for region in itertools.islice(cfg_list, sdfg.cfg_id + 1, None):
        nested = isinstance(region, SDFG)
        if nested:
            parent = None if region.parent is None else region.parent.parent_graph
        else:
            parent = region.parent_graph
        parent_owned = owned.get(parent)
        if parent_owned is None:
            break
        owned[region] = parent_owned and not nested
    return owned


def outer_names(sdfg: SDFG) -> tuple[dict[str, Any], set[str], set[str]]:
    """The names ``sdfg`` already uses that inlining must not reuse.

    :param sdfg: The SDFG the nested SDFG is inlined into.
    :returns: ``sdfg``'s symbols plus those its interstate edges define (untyped), every interstate
              assignment target and loop variable of ``sdfg`` itself, and the label of every block
              in its tree, nested SDFGs included.
    """
    symbols = {str(k): v for k, v in sdfg.symbols.items()}
    assignments: set[str] = set()
    labels: set[str] = set()
    # A region reached through a nested SDFG only contributes labels.
    for region, own in listed_subtree(sdfg).items():
        labels.update([block._label for block in region.nodes()])
        if own:
            assigned_in_region(region, assignments, symbols)
    return symbols, assignments, labels


class OuterNames:
    """What :func:`outer_names`, :func:`tasklet_connector_names` and ``is_scope_bound_name`` read off an SDFG, counted
    per use. A sweep that inlines into one SDFG again and again walks it once: whoever changes a block discards it before
    the change and adds it after, and counts the interstate edges it replaces."""

    def __init__(self, sdfg: SDFG) -> None:
        self.sdfg = sdfg
        self.labels: Counter[str] = Counter()
        self.assigned: Counter[str] = Counter()
        self.defined: Counter[str] = Counter()
        self.connectors: Counter[str] = Counter()
        self.scoped: Counter[str] = Counter()
        self.count_region(sdfg, 1, True)

    def add(self, *blocks: ControlFlowBlock) -> None:
        for block in blocks:
            self.count_block(block, 1, True)

    def discard(self, *blocks: ControlFlowBlock) -> None:
        for block in blocks:
            self.count_block(block, -1, True)

    def count(self, uses: Counter[str], names: Iterable[str], sign: int) -> None:
        for name in names:
            left = uses[name] + sign
            if left < 0:
                raise RuntimeError(f"A block using {name!r} changed while its names were counted")
            if left:
                uses[name] = left
            else:
                del uses[name]

    def count_edges(self, edges: Iterable[Edge[InterstateEdge]], sign: int) -> None:
        for edge in edges:
            if edge.data.assignments:
                self.count(self.assigned, edge.data.assignments, sign)
                self.count(self.defined, edge.data.new_symbol_names(), sign)

    def count_block(self, block: ControlFlowBlock, sign: int, own: bool) -> None:
        """Counts ``block`` and what is below it; a block of a nested SDFG (not ``own``) only contributes labels."""
        self.count(self.labels, [block.label], sign)
        if isinstance(block, AbstractControlFlowRegion):
            self.count_region(block, sign, own)
        elif isinstance(block, SDFGState):
            for node in block.nodes():
                if isinstance(node, nodes.NestedSDFG):
                    if node.sdfg is not None:
                        self.count_region(node.sdfg, sign, False)
                elif own and isinstance(node, nodes.Tasklet):
                    self.count(self.connectors, node.in_connectors.keys() | node.out_connectors.keys(), sign)
                elif own and isinstance(node, nodes.EntryNode):
                    self.count(self.scoped, scope_bindings(node), sign)

    def count_region(self, region: AbstractControlFlowRegion, sign: int, own: bool) -> None:
        if own:
            if isinstance(region, LoopRegion) and region.loop_variable:
                self.count(self.assigned, [region.loop_variable], sign)
                if region.init_statement is not None:
                    self.count(self.scoped, [region.loop_variable], sign)
            self.count_edges(region.edges(), sign)
        for block in region.nodes():
            self.count_block(block, sign, own)

    def outer(self) -> tuple[dict[str, Any], set[str], set[str]]:
        """:func:`outer_names` of the SDFG."""
        symbols = {**{str(k): v for k, v in self.sdfg.symbols.items()}, **dict.fromkeys(self.defined)}
        return symbols, set(self.assigned), set(self.labels)


def names_bound_at(state: SDFGState, node: nodes.Node) -> set[str]:
    """The names that mean something at ``node``: the symbols of its SDFG, what the loops and interstate edges of the
    regions around ``state`` bind, and what the scopes around ``node`` bind."""
    names = {str(symbol) for symbol in state.sdfg.symbols}
    region = state.parent_graph
    while region is not None:
        assigned_in_region(region, names)
        region = None if isinstance(region, SDFG) else region.parent_graph
    scope = state.scope_dict()
    entry = scope[node]
    while entry is not None:
        names.update(scope_bindings(entry))
        entry = scope[entry]
    return names


def scope_bindings(entry: nodes.EntryNode) -> list[str]:
    """The names ``entry`` binds in its scope: map parameters and dynamic range connectors."""
    params = entry.map.params if isinstance(entry, nodes.MapEntry) else [entry.consume.pe_index]
    return [*params, *(conn for conn in entry.in_connectors if not conn.startswith("IN_"))]


def rename_shadowing_scopes(state: SDFGState, nsdfg_node: nodes.NestedSDFG) -> None:
    """Rename what the scopes of a nested SDFG bind under a name that already means something where the SDFG is inlined.

    ``for i: f(A[i], i)`` with a ``Map i`` in ``f`` would otherwise become a map inside the loop that hides the loop's
    ``i``: a value or a memlet naming the loop's ``i`` that any later pass moves into the map would read the map's.

    :param state: The state holding ``nsdfg_node``.
    :param nsdfg_node: The nested SDFG about to be inlined.
    """
    nsdfg = nsdfg_node.sdfg
    entries = [(st, n) for st in nsdfg.states() for n in st.nodes() if isinstance(n, nodes.EntryNode)]
    inner = {name for _, entry in entries for name in scope_bindings(entry)}
    if not inner:
        return
    outer = names_bound_at(state, nsdfg_node)
    if inner.isdisjoint(outer):
        return
    taken = {*outer, *inner, *state.sdfg.arrays, *nsdfg.arrays, *(str(symbol) for symbol in nsdfg.symbols)}
    for region in nsdfg.all_control_flow_regions():
        assigned_in_region(region, taken)
    for nested_state, entry in entries:
        renames: dict[str, str] = {}
        for name in scope_bindings(entry):
            if name in outer:
                renames[name] = utils.find_new_name(name, taken)
                taken.add(renames[name])
        if not renames:
            continue
        entry.in_connectors = {renames.get(conn, conn): dtype for conn, dtype in entry.in_connectors.items()}
        for edge in nested_state.in_edges(entry):
            edge.dst_conn = renames.get(edge.dst_conn, edge.dst_conn)
        replace_dict(nested_state.scope_subgraph(entry), renames)


def assigned_in_region(
    region: AbstractControlFlowRegion, assignments: set[str], symbols: dict[str, Any] | None = None
) -> None:
    """Add what ``region`` itself binds: its loop variable and interstate assignment targets, and to ``symbols`` the
    names its edges define."""
    # A loop is a block of the region owning it. A while loop's ``loop_variable`` is ``""``: no name.
    if isinstance(region, LoopRegion) and region.loop_variable:
        assignments.add(region.loop_variable)
    for ise in region.edges():
        if ise.data.assignments:
            assignments.update(ise.data.assignments)
            if symbols is not None:
                # Only the names are ever read, so the types ``new_symbols`` would infer are not.
                symbols.update(ise.data.new_symbol_names())


def disambiguate_code_connectors(nsdfg: SDFG, reserved_names: set[str]) -> None:
    """Rename tasklet connectors that clash with outer-scope names.

    After inlining, a tasklet connector whose name coincides with an outer
    array, symbol, constant, or assignment target would fail validation (and
    could confuse code generation). Rename such connectors to fresh names and
    update the connecting edges and the tasklet code.

    Library nodes are exempt: their connector names are part of the node's
    interface (ONNX schema parameters, BLAS operand names), and expansions look
    them up by name. Renaming one silently unbinds the node from its schema --
    the name is not recoverable from connector order either, e.g. an ONNX Gemm
    carries ``B, A, C`` against schema order ``A, B, C``. A library-node
    connector is not emitted as an identifier at this point anyway: expansion
    turns it into a nested-SDFG boundary, which has its own scope.
    """
    for nstate in nsdfg.states():
        for node in list(nstate.nodes()):
            if not isinstance(node, nodes.Tasklet):
                continue
            used = set(node.in_connectors.keys()) | set(node.out_connectors.keys())
            renames: dict[str, str] = {}
            for conn in used:
                if conn in reserved_names:
                    renames[conn] = utils.find_new_name(conn, reserved_names | used)
            if not renames:
                continue
            node.in_connectors = {renames.get(k, k): v for k, v in node.in_connectors.items()}
            node.out_connectors = {renames.get(k, k): v for k, v in node.out_connectors.items()}
            for edge in list(nstate.in_edges(node)):
                if edge.dst_conn in renames:
                    helpers.redirect_edge(nstate, edge, new_dst_conn=renames[edge.dst_conn])
            for edge in list(nstate.out_edges(node)):
                if edge.src_conn in renames:
                    helpers.redirect_edge(nstate, edge, new_src_conn=renames[edge.src_conn])
            if node.code.language is dtypes.Language.Python:
                tasklet_replace_code(node, renames)
            # tasklet_replace_code only rewrites symbols on the right-hand side of Python code;
            # the token replacement renames assignment targets and every C++ use.
            node.code = CodeBlock(token_replace_dict(node.code.as_string, renames), language=node.code.language)


def tasklet_connector_names(sdfg: SDFG) -> set[str]:
    """The connector names of every tasklet in ``sdfg``'s own namespace (not inside nested SDFGs)."""
    return {
        conn
        for state in sdfg.states()
        for node in state.nodes()
        if isinstance(node, nodes.Tasklet)
        for conn in node.in_connectors.keys() | node.out_connectors.keys()
    }


def holds_constant(sdfg: SDFG, name: str, dtype: data.Data, value: Any) -> bool:
    """Whether visible constant ``name`` in ``sdfg`` has ``dtype`` and value ``value``."""
    while sdfg is not None and name not in sdfg.constants_prop:
        sdfg = sdfg.parent_sdfg
    if sdfg is None:
        return False
    own_type, own_value = sdfg.constants_prop[name]
    own_value, value = np.asarray(own_value), np.asarray(value)
    return own_type == dtype and own_value.dtype == value.dtype and np.array_equal(own_value, value)


@make_properties
@transformation.explicit_cf_compatible
class InlineMultistateSDFG(transformation.SingleStateTransformation):
    """
    Inlines a multi-state nested SDFG into a top-level SDFG. This only happens
    if the state has the nested SDFG node isolated (i.e., only containing it
    and input/output access nodes), and thus the state machines can be combined.
    """

    nested_sdfg = transformation.PatternNode(nodes.NestedSDFG)

    #: The names of the SDFG inlined into, kept by a caller that inlines into it repeatedly; walked when ``None``.
    names: OuterNames | None = None

    @staticmethod
    def annotates_memlets():
        return True

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.nested_sdfg)]

    def can_be_applied(self, state: SDFGState, expr_index, sdfg: SDFG, permissive=False):
        nested_sdfg = self.nested_sdfg
        if nested_sdfg.no_inline:
            return False

        # Not nested in scope
        if state.entry_node(nested_sdfg) is not None:
            return False

        # A return spliced into the caller becomes a return OF the caller, killing the code after the
        # call site. `apply` drops a trailing return; any other one stays nested, where code
        # generation gives the callee its own exit (and canonicalization keeps the callee's loop nest
        # whole, which nussinov's wavefront skew needs).
        returns = [blk for blk in nested_sdfg.sdfg.all_control_flow_blocks() if isinstance(blk, ReturnBlock)]
        if returns and set(returns) - set(_trailing_returns(nested_sdfg.sdfg)):
            return False

        # A block no edge surely leaves can run off the callee and back to the caller; spliced, it would end the caller.
        callee = nested_sdfg.sdfg
        for block in callee.nodes():
            exits = callee.out_edges(block)
            if exits and not any(e.data.is_unconditional() for e in exits):
                if len(exits) != 2 or sympy.Not(exits[0].data.condition_sympy()) != exits[1].data.condition_sympy():
                    return False

        # Must be
        # - connected to access nodes only
        # - read full subsets
        # - not use views inside
        for edge in state.in_edges(nested_sdfg):
            if helpers.ordering_edge(state, edge):
                continue  # isolating the nested SDFG runs its source first
            if edge.data.data is None:
                return False

            if not isinstance(edge.src, nodes.AccessNode):
                return False

            outer_desc = sdfg.arrays[edge.data.data]
            if isinstance(outer_desc, data.View):
                return False

            # We can not compare shapes directly, we have to consider the symbol map
            #  for that. Clone the descriptor because the operation is inplace.
            inner_desc = nested_sdfg.sdfg.arrays[edge.dst_conn].clone()
            symbolic.safe_replace(nested_sdfg.symbol_mapping, lambda m: replace_properties_dict(inner_desc, m))
            if not _same_layout(outer_desc, inner_desc):
                return False

        for edge in state.out_edges(nested_sdfg):
            if edge.data.data is None:
                return False

            if not isinstance(edge.dst, nodes.AccessNode):
                return False

            outer_desc = sdfg.arrays[edge.data.data]
            if isinstance(outer_desc, data.View):
                return False

            inner_desc = nested_sdfg.sdfg.arrays[edge.src_conn].clone()
            symbolic.safe_replace(nested_sdfg.symbol_mapping, lambda m: replace_properties_dict(inner_desc, m))
            if not _same_layout(outer_desc, inner_desc):
                return False

        if not helpers.isolate_nested_sdfg(state, nsdfg_node=nested_sdfg, test_if_applicable=True):
            return False

        return True

    def apply(self, outer_state: SDFGState, sdfg: SDFG):
        nsdfg_node = self.nested_sdfg
        nsdfg: SDFG = nsdfg_node.sdfg
        names = self.names
        if names is not None:
            names.discard(outer_state)

        # Says nothing the caller's state machine needs.
        for blk in _trailing_returns(nsdfg):
            nsdfg.remove_node(blk)
        rename_shadowing_scopes(outer_state, nsdfg_node)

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

        # Isolate the nested SDFG in a separate state.
        predecessor_state, nsdfg_state, successor_state = helpers.isolate_nested_sdfg(
            state=outer_state, nsdfg_node=nsdfg_node
        )

        # Find original source/destination edges (there is only one edge per
        # connector, according to match)
        inputs: dict[str, MultiConnectorEdge] = {}
        outputs: dict[str, MultiConnectorEdge] = {}
        for e in nsdfg_state.in_edges(nsdfg_node):
            inputs[e.dst_conn] = e
        for e in nsdfg_state.out_edges(nsdfg_node):
            outputs[e.src_conn] = e

        # Replace symbols using invocation symbol mapping.
        #
        # Split the mapping into IDENTITY (``inner_K = inner_K``) and
        # NON-IDENTITY (``inner_K = outer_expr``). Only the non-identity
        # entries change anything; substituting them inline would
        # propagate ``outer_expr`` into every memlet/condition that
        # referenced ``inner_K``. Instead we lower the non-identity
        # entries to interstate-edge ASSIGNMENTS on the edge
        # ``predecessor_state -> source`` (the edge that enters the
        # inlined SDFG), so the inner code keeps using ``inner_K`` and
        # the parent sees ``inner_K = outer_expr`` as a normal iedge
        # assignment. Inner symbols absent from the outer scope get
        # added to the outer SDFG's symbol table with their inner
        # type, preserving the strict-typing contract. A constant value
        # (``{'M': 20}``) is substituted instead: there is no expression to
        # propagate, and the inlined descriptors become constant-sized --
        # unless the nested SDFG assigns the symbol, whose later values the
        # constant would overwrite (a loop counter it seeds).
        nested_assigned: set[str] = set()
        for region in nsdfg.all_control_flow_regions():
            assigned_in_region(region, nested_assigned)
        identity_mapping: dict[Any, Any] = {}
        constant_mapping: dict[Any, Any] = {}
        non_identity_mapping: dict[str, str] = {}
        for k, v in nsdfg_node.symbol_mapping.items():
            if str(k) == str(v):
                identity_mapping[k] = v
            elif not symbolic.issymbolic(v) and str(k) not in nested_assigned:
                constant_mapping[k] = v
            else:
                non_identity_mapping[str(k)] = symbolic.symstr(v)
        # Two-step replacement (N -> __dacesym_N --> map[N]) for any
        # identity entries we want safe_replace's clash-handling for.
        if identity_mapping or constant_mapping:
            symbolic.safe_replace({**identity_mapping, **constant_mapping}, nsdfg.replace_dict)

        # The replacement restates the descriptors of this SDFG and the symbol mappings of the nested SDFGs within,
        # but not the connector descriptors inside those. Symbol mapping entries that are not plain symbols (e.g.,
        # ``{'M': 20}``) are kept on the node rather than folded, so an inner nested SDFG connected to ``X[M, K]`` still
        # reads ``[M, K]`` while ``X`` became ``X[20, K]``. Integrating the nested SDFGs restates those connectors.
        dealias.integrate_nested_sdfgs_within(nsdfg)

        #######################################################
        # Collect and modify interstate edges as necessary

        # One walk for every outer name below. Isolating the nested SDFG only moves interstate edges
        # (and adds assignment-free ones), so the symbols the edges define are the same here as before it.
        if names is None:
            outer_symbols, outer_assignments, node_names = outer_names(sdfg)
        else:
            names.add(predecessor_state, nsdfg_state, successor_state)
            outer_symbols, outer_assignments, node_names = names.outer()
            names.discard(nsdfg_state)

        # Ordered: the assignments of the inlined edges, and so the generated code, follow the renaming below
        inner_assignments: OrderedSet[str] = OrderedSet()
        for e in nsdfg.all_interstate_edges():
            inner_assignments |= e.data.assignments.keys()
        edge_assigned = set(inner_assignments)
        loop_variables = OrderedSet(
            b.loop_variable for b in nsdfg.all_control_flow_blocks() if isinstance(b, LoopRegion) and b.loop_variable
        )
        inner_assignments |= loop_variables
        # The non-identity symbol_mapping keys are lowered below to interstate-edge assignments
        # (``inner_K = outer_expr``) planted on the edge entering the inlined SDFG, i.e. they become
        # symbols *defined* inside the inlined region. Treat them like inner assignments so that, if such a
        # key collides with a symbol used elsewhere in the outer SDFG (e.g. a callback of the same name used
        # by a sibling branch), it is disambiguated to a fresh name instead of hijacking the outer symbol
        # and dropping it from the compiled signature (which left an uninitialized callback pointer -> crash).
        inner_assignments |= non_identity_mapping.keys()

        # Loop variables are not declared symbols
        allnames = set(outer_symbols.keys()) | set(sdfg.arrays.keys()) | outer_assignments
        # Declared in the parent below, which a scope binding the name there forbids, and so does a tasklet connector
        declared = (edge_assigned - loop_variables) | non_identity_mapping.keys()
        parent_connectors: set[str] = set()
        parent_scoped: set[str] = set()
        inner_scoped: set[str] = set()
        if declared or inner_assignments:
            parent_connectors = tasklet_connector_names(sdfg) if names is None else set(names.connectors)
            parent_scoped = scope_bound_names(sdfg) if names is None else set(names.scoped)
            inner_scoped = scope_bound_names(nsdfg)
        allnames |= {name for name in declared if name in parent_connectors or name in parent_scoped}
        assignments_to_replace = inner_assignments & (outer_assignments | allnames)
        # Inner symbols that received their value from an IDENTITY symbol-mapping entry
        # (outer ``K`` -> inner ``K``, lowered above via ``safe_replace`` as a no-op rename).
        # Renaming such a symbol on collision (below) severs that implicit outer->inner link.
        identity_names = {str(k) for k in identity_mapping}
        sym_replacements: dict[str, str] = {}
        forbidden_names = allnames | parent_connectors | parent_scoped | inner_scoped
        for assign in assignments_to_replace:
            newname = utils.find_new_name(assign, forbidden_names)
            allnames.add(newname)
            forbidden_names.add(newname)
            # A loop variable stays bound by its loop; declaring its new name too would be invalid
            if assign not in loop_variables:
                outer_symbols[newname] = nsdfg.symbols.get(assign, None)
            sym_replacements[assign] = newname
            # ``assign`` was inner == outer (identity map) but is now renamed to ``newname``; the
            # outer value no longer reaches the inlined region. Re-establish it as a non-identity
            # assignment ``newname = assign`` (planted on the entry edge below) so the inlined
            # region is initialized from the outer symbol -- otherwise ``newname`` is undefined
            # (e.g. an external loop-init symbol whose inner name collides with the outer one).
            if assign in identity_names:
                non_identity_mapping[assign] = assign
        nsdfg.replace_dict(sym_replacements)
        # A symbol the inlined region assigns keeps the type the nested SDFG declares for it; undeclared in the
        # parent, codegen would infer one from the assigned value (a float set to ``3`` became an int64_t)
        for inner in sorted((edge_assigned - loop_variables) | non_identity_mapping.keys()):
            name = sym_replacements.get(inner, inner)
            dtype = nsdfg.symbols.get(name, nsdfg.symbols.get(inner))
            if dtype is not None and name not in sdfg.symbols:
                sdfg.add_symbol(name, dtype, scope_bound=None if names is None else names.scoped)

        #######################################################
        # Collect and modify access nodes as necessary

        # A tasklet connector may not share its name with a container (validation rejects it). The inlined
        # tasklets join the parent's, so one whose connector names a parent container is renamed (connector
        # and code only: a nested container of the same name keeps it), and no inlined transient takes a name
        # either set of tasklets uses.
        disambiguate_code_connectors(
            nsdfg,
            set(sdfg.arrays) | set(nsdfg.arrays) | set(outer_symbols) | set(sdfg.symbols) | set(sdfg.constants),
        )
        # Built on the first transient that needs it: the scan covers every state of the parent
        connectors: set[str] | None = None

        # Mapping from nested transient name to top-level name
        transients: dict[str, str] = {}

        # All transients become transients of the parent (if data already
        # exists, find new name). Their shapes may name symbols the inlined scopes bind, which are not declared.
        bound = scope_bound_names(nsdfg)
        for nstate in nsdfg.states():
            for node in nstate.nodes():
                if isinstance(node, nodes.AccessNode):
                    datadesc = nsdfg.arrays[node.data]
                    if node.data not in transients and datadesc.transient:
                        new_name = node.data
                        if connectors is None:
                            own = tasklet_connector_names(sdfg) if names is None else set(names.connectors)
                            connectors = own | tasklet_connector_names(nsdfg)
                        if (
                            new_name in sdfg.arrays
                            or new_name in outer_symbols
                            or new_name in sdfg.constants
                            or new_name in connectors
                        ):
                            new_name = utils.find_new_name(f"{nsdfg.label}_{node.data}", connectors)

                        # Allocated before the entry edge binds the mapped symbols its shape names
                        if datadesc.lifetime is dtypes.AllocationLifetime.Persistent:
                            mapped = {sym_replacements.get(k, k): v for k, v in non_identity_mapping.items()}
                            symbolic.safe_replace(mapped, lambda m: replace_properties_dict(datadesc, m))
                        name = sdfg.add_datadesc(new_name, datadesc, find_new_name=True, bound_names=bound)
                        transients[node.data] = name

        # All constants (and associated transients) become constants of the parent
        renamed_constants: dict[str, str] = {}
        for cstname, (csttype, cstval) in nsdfg.constants_prop.items():
            # The parent's own constant of the same name, type and value is this one: nesting copied it down
            if cstname not in transients and holds_constant(sdfg, cstname, csttype, cstval):
                continue
            if not sdfg.is_name_free(cstname):
                if cstname in transients:
                    newname = transients[cstname]
                else:
                    newname = sdfg.find_new_constant(cstname)
                    transients[cstname] = newname
                    renamed_constants[cstname] = newname
                sdfg.constants_prop[newname] = (csttype, cstval)
            else:
                sdfg.constants_prop[cstname] = (csttype, cstval)
        # A constant table only interstate edges read has no access node to move its descriptor with
        for cstname in nsdfg.constants_prop:
            name = transients.get(cstname, cstname)
            if cstname in nsdfg.arrays and nsdfg.arrays[cstname].transient and name not in sdfg.arrays:
                sdfg.add_datadesc(name, dc(nsdfg.arrays[cstname]))
        # Code and memlets read a constant by name, too
        if renamed_constants:
            nsdfg.replace_dict(renamed_constants)

        #######################################################
        # Replace data on inlined SDFG nodes/edges

        # Replace data names with their top-level counterparts
        repldict = {}
        repldict.update(transients)
        repldict.update({k: v.data.data for k, v in itertools.chain(inputs.items(), outputs.items())})

        symbolic.safe_replace(repldict, lambda m: replace_datadesc_names(nsdfg, m), value_as_string=True)

        # Make unique names for all control-flow blocks that move. Those of an SDFG nested further keep theirs: two nests
        # with equal bodies stay equal, and share one function
        for node in nsdfg.all_control_flow_blocks():
            if node.label in node_names:
                node_name = utils.find_new_name(node.label, node_names)
                node.label = node_name
            node_names.add(node.label)

        # Rename code-node connectors that would clash with outer arrays, symbols,
        # constants, or interstate assignments once the nodes are in the parent.
        reserved_names = (
            allnames | set(sdfg.symbols) | set(sdfg.constants) | set(sdfg.constants_prop.keys()) | outer_assignments
        )
        disambiguate_code_connectors(nsdfg, reserved_names)

        #######################################################
        # Add nested SDFG states into top-level SDFG

        outer_start_state = outer_state.parent_graph.start_block

        outer_state.parent_graph.add_nodes_from(nsdfg.nodes())
        for ise in nsdfg.edges():
            outer_state.parent_graph.add_edge(ise.src, ise.dst, ise.data)
        move_scopes(nsdfg, sdfg)
        # The entry edge binds the mapped symbols: what is assumed of one is checked of the value it is mapped to
        mapped = {
            sym_replacements.get(name, name): symbolic.pystr_to_symbolic(value)
            for name, value in non_identity_mapping.items()
        }
        sdfg.symbol_repo.runtime_assumptions.update(
            relation.replaced(mapped) for relation in nsdfg.symbol_repo.runtime_assumptions
        )

        #######################################################
        # Reconnect inlined SDFG

        source = nsdfg.start_state
        sinks = nsdfg.sink_nodes()

        # Apply disambiguation rename to non-identity symbol-mapping keys
        # so the iedge assignments use the post-rename name.
        non_identity_mapping = {sym_replacements.get(k, k): v for k, v in non_identity_mapping.items()}

        # Replace nested SDFG parents with new SDFG
        for nstate in nsdfg.states():
            nstate.sdfg = sdfg
            for node in nstate.nodes():
                if isinstance(node, nodes.NestedSDFG):
                    node.sdfg.parent_sdfg = sdfg
                    node.sdfg.parent_nsdfg_node = node

        # A key only the connector descriptors used binds nothing once the parent's containers replace them; the
        # inlined states resolve their containers in the parent now.
        used_inside = set()
        for block in nsdfg.nodes():
            used_inside |= block.used_symbols(all_symbols=True)
        for ise in nsdfg.edges():
            used_inside |= ise.data.free_symbols
        # A state's used symbols leave out every map parameter it defines, so a key named like an inner map's
        #  parameter (``__i0``) and also read outside that map would be dropped; every memlet counts
        for inner_state in nsdfg.states():
            for edge in inner_state.edges():
                used_inside |= set(map(str, edge.data.free_symbols))
        non_identity_mapping = {k: v for k, v in non_identity_mapping.items() if k in used_inside}

        # Reconnect state machine. For each edge ``predecessor -> nsdfg_state``
        # we redirect it to ``predecessor -> source``; while doing so, plant the
        # non-identity symbol_mapping entries as interstate-edge assignments
        # on that edge. The inner code keeps its inner-symbol names and the
        # parent's state machine binds them on entry.
        if names is not None:
            names.count_edges(outer_state.parent_graph.all_edges(nsdfg_state), -1)
        for e in outer_state.parent_graph.in_edges(nsdfg_state):
            new_data = e.data
            if non_identity_mapping:
                new_data = dc(new_data)
                # Existing assignments win (caller may have already bound
                # the same name); add only those that aren't already there.
                for sym, expr in non_identity_mapping.items():
                    if sym not in new_data.assignments:
                        new_data.assignments[sym] = expr
            # An interstate assignment binds its name, so the outer SDFG declares none: a declaration would also stop a
            #  loop lifted around the assignment from binding it
            outer_state.parent_graph.add_edge(e.src, source, new_data)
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

        #######################################################
        # Remove nested SDFG and state
        outer_state.parent_graph.remove_node(nsdfg_state)
        if names is not None:
            names.add(*nsdfg.nodes())
            names.count_edges(outer_state.parent_graph.all_edges(*nsdfg.nodes()), 1)

        return nsdfg.nodes()
