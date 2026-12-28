# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Demotion of symbols that hold data to scalars."""

import ast
from typing import Any

from dace import data, dtypes, properties, symbolic, utils
from dace.memlet import Memlet
from dace.sdfg import SDFG, InterstateEdge, SDFGState, nodes
from dace.sdfg.replace import replace_in_codeblock, tokenize_cpp
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.transformation import pass_pipeline as ppl
from dace.transformation.transformation import explicit_cf_compatible


def names_in_code(code: str | ast.AST | list[ast.AST]) -> set[str]:
    """Every identifier in ``code``. A string holds C++, which has no AST here."""
    if isinstance(code, str):
        return set(tokenize_cpp.findall(code))
    trees = code if isinstance(code, list) else [code]
    return {node.id for tree in trees for node in ast.walk(tree) if isinstance(node, ast.Name)}


def names_in_subscripts(code: str | ast.AST | list[ast.AST]) -> set[str]:
    """The names that select an element in ``code``, such as ``k`` in ``A[k] > 0``."""
    if isinstance(code, str):
        return names_in_code(code)
    trees = code if isinstance(code, list) else [code]
    slices = [node.slice for tree in trees for node in ast.walk(tree) if isinstance(node, ast.Subscript)]
    return names_in_code(slices)


def assigned_values(sdfg: SDFG) -> dict[str, list[ast.expr]]:
    """Every value the interstate edges of ``sdfg`` assign, by symbol."""
    values: dict[str, list[ast.expr]] = {}
    for edge in sdfg.all_interstate_edges():
        for name, value in edge.data.assignments.items():
            values.setdefault(name, []).append(ast.parse(str(value).strip(), mode="eval").body)
    return values


def structural_symbols(sdfg: SDFG) -> set[str]:
    """
    Collects the names the structure of ``sdfg`` is written in: data accesses, shapes, map ranges, loop domains, and
    the symbol mappings of nested SDFGs that use the mapped name structurally. Names a scope defines are included, as
    they shadow a symbol of the same name.

    :param sdfg: The SDFG to scan. Of a nested SDFG only the symbol mapping counts.
    :return: The names that must stay symbols.
    """
    names = {str(s) for desc in sdfg.arrays.values() for s in desc.free_symbols}
    for region in sdfg.all_control_flow_regions():
        if isinstance(region, LoopRegion):
            if region.loop_variable:
                names.add(region.loop_variable)
            for code in region.get_meta_codeblocks():
                names |= names_in_code(code.code)
        elif isinstance(region, ConditionalBlock):
            for code in region.get_meta_codeblocks():
                names |= names_in_subscripts(code.code)
    for edge in sdfg.all_interstate_edges():
        names |= names_in_subscripts(edge.data.condition.code)
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, nodes.NestedSDFG):
                inner_structural = structural_inner_symbols(node)
                for inner, value in node.symbol_mapping.items():
                    if inner in inner_structural:
                        names |= {str(s) for s in symbolic.pystr_to_symbolic(value).free_symbols}
            elif isinstance(node, nodes.Tasklet):
                if node.language is dtypes.Language.Python:
                    names |= names_in_subscripts(node.code.code)
            else:
                names |= node.free_symbols | node.new_symbol_names(sdfg, state)
        for edge in state.edges():
            names |= {str(s) for s in edge.data.free_symbols}

    # ``j = k`` makes ``k`` the same index as ``j``. ``j = k + 1`` does not: an interstate edge can read a scalar.
    values = assigned_values(sdfg)
    for assigned in values.values():
        names |= names_in_subscripts(assigned)
    stack = list(names & values.keys())
    while stack:
        copied = {value.id for value in values[stack.pop()] if isinstance(value, ast.Name)} - names
        names |= copied
        stack.extend(copied & values.keys())
    return names


def structural_inner_symbols(node: nodes.NestedSDFG) -> set[str]:
    """The symbols that must stay in the symbol mapping of ``node``. One the nested SDFG reassigns is among them,
    since a write to an input scalar would reach the parent."""
    return structural_symbols(node.sdfg) | assigned_values(node.sdfg).keys()


def is_boolean(value: ast.expr, sdfg: SDFG) -> bool:
    """Whether ``value`` is a comparison, a logical operation, a boolean literal or a read of a boolean container."""
    if isinstance(value, ast.UnaryOp):
        return isinstance(value.op, ast.Not)
    if isinstance(value, ast.Constant):
        return isinstance(value.value, bool)
    if isinstance(value, ast.Subscript):
        value = value.value
    if isinstance(value, ast.Name):
        return value.id in sdfg.arrays and sdfg.arrays[value.id].dtype == dtypes.bool
    return isinstance(value, (ast.Compare, ast.BoolOp))


def reads_single_elements(value: ast.expr, sdfg: SDFG) -> bool:
    """Whether a memlet can express every container read in ``value``: not ``A[idx[i]]``, ``A is None`` or a structure
    member."""
    if names_in_subscripts(value) & sdfg.arrays.keys():
        return False
    subscripted = [node.value for node in ast.walk(value) if isinstance(node, ast.Subscript)]
    whole = [node for node in ast.walk(value) if isinstance(node, ast.Name) and node not in subscripted]
    return all(isinstance(sdfg.arrays[n.id], data.Scalar) for n in whole if n.id in sdfg.arrays)


class ContainerReadsToConnectors(ast.NodeTransformer):
    """Replaces each container read of an expression by a connector, one per distinct memlet."""

    def __init__(self, sdfg: SDFG) -> None:
        self.arrays = sdfg.arrays
        self.connectors: dict[str, str] = {}  # By memlet

    def connect(self, memlet: str) -> ast.Name:
        return ast.Name(id=self.connectors.setdefault(memlet, f"_in{len(self.connectors)}"), ctx=ast.Load())

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        if isinstance(node.value, ast.Name) and node.value.id in self.arrays:
            return self.connect(ast.unparse(node))
        return self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> ast.AST:
        return self.connect(f"{node.id}[0]") if node.id in self.arrays else node


def add_assignment_tasklet(state: SDFGState, name: str, value: str) -> None:
    """Adds ``name = value``, taken from an interstate edge, to ``state``. The expression stays as written, because
    reordering it changes the rounding."""
    reads = ContainerReadsToConnectors(state.sdfg)
    code = ast.unparse(reads.visit(ast.parse(value.strip(), mode="eval")))
    tasklet = state.add_tasklet(
        f"assign_{name}", dict.fromkeys(reads.connectors.values()), {"_out": None}, f"_out = {code}"
    )
    accesses: dict[str, nodes.AccessNode] = {}
    for expr, connector in reads.connectors.items():
        memlet = Memlet(expr)
        if memlet.data not in accesses:
            accesses[memlet.data] = state.add_read(memlet.data)
        state.add_edge(accesses[memlet.data], None, tasklet, connector, memlet)
    state.add_edge(tasklet, "_out", state.add_write(name), None, Memlet(f"{name}[0]"))


def connect_scalar(
    state: SDFGState, scalar: str, node: nodes.CodeNode, connector: str, scope: nodes.EntryNode | None
) -> None:
    """Feeds ``scalar`` into ``connector`` of ``node``, which is in ``scope``, through every scope around it."""
    node.add_in_connector(connector)
    entries: list[nodes.EntryNode] = []
    while scope is not None:
        entries.insert(0, scope)
        scope = state.entry_node(scope)
    state.add_memlet_path(state.add_read(scalar), *entries, node, dst_conn=connector, memlet=Memlet(f"{scalar}[0]"))


def pass_as_dataflow(state: SDFGState, node: nodes.NestedSDFG, name: str) -> None:
    """Turns every symbol mapping of ``node`` that reads the scalar ``name`` into an input connector."""
    sdfg = state.sdfg
    scope = state.entry_node(node)
    for inner, value in list(node.symbol_mapping.items()):
        expr = symbolic.pystr_to_symbolic(value)
        if name not in {str(s) for s in expr.free_symbols}:
            continue
        dtype = node.sdfg.symbols[inner]
        demote_symbol(node.sdfg, inner, dtype, transient=False)
        if str(expr) == name and dtype == sdfg.arrays[name].dtype:
            connect_scalar(state, name, node, inner, scope)
            continue
        # A connector carries a container, so a tasklet computes the expression first
        argument, _ = sdfg.add_scalar(f"{inner}_arg", dtype, transient=True, find_new_name=True)
        tasklet = state.add_tasklet(argument, {}, {"_out": None}, f"_out = {symbolic.symstr(expr)}")
        read_scalar_in_tasklet(state, tasklet, name, scope)
        access = state.add_access(argument)
        state.add_edge(tasklet, "_out", access, None, Memlet(f"{argument}[0]"))
        node.add_in_connector(inner)
        state.add_edge(access, None, node, inner, Memlet(f"{argument}[0]"))


def read_scalar_in_tasklet(state: SDFGState, tasklet: nodes.Tasklet, name: str, scope: nodes.EntryNode | None) -> None:
    """Reads the scalar ``name`` through a connector if the code of ``tasklet``, which is in ``scope``, names it."""
    connectors = tasklet.in_connectors.keys() | tasklet.out_connectors.keys()
    if name in connectors or name not in names_in_code(tasklet.code.code):
        return
    connector = utils.find_new_name(f"_in_{name}", connectors)
    replace_in_codeblock(tasklet.code, {name: connector}, tasklet, state.sdfg)
    connect_scalar(state, name, tasklet, connector, scope)


def demote_symbol(sdfg: SDFG, name: str, dtype: dtypes.typeclass, transient: bool = True) -> None:
    """
    Replaces a non-structural symbol by a scalar of the same name. Tasklets and nested SDFGs read it through
    connectors, and a tasklet in a new state replaces each assignment.

    :param sdfg: The SDFG that uses the symbol.
    :param name: The symbol.
    :param dtype: The type of the scalar.
    :param transient: False if the parent SDFG passes the value in.
    """
    if name in sdfg.symbols:
        sdfg.remove_symbol(name)
    sdfg.add_scalar(name, dtype, transient=transient)
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, nodes.Tasklet):
                read_scalar_in_tasklet(state, node, name, state.entry_node(node))
            elif isinstance(node, nodes.NestedSDFG):
                pass_as_dataflow(state, node, name)
    for edge in list(sdfg.all_interstate_edges()):
        if name not in edge.data.assignments:
            continue
        value = str(edge.data.assignments.pop(name))
        # On the edge itself: a state before ``edge.dst`` would also run on every other path into it
        region = edge.src.parent_graph
        state = region.add_state(f"assign_{name}")
        region.remove_edge(edge)
        region.add_edge(edge.src, state, edge.data)
        region.add_edge(state, edge.dst, InterstateEdge())
        add_assignment_tasklet(state, name, value)


@properties.make_properties
@explicit_cf_compatible
class DemoteNonStructuralSymbols(ppl.Pass):
    """
    Demotes symbols that hold data to scalars, and their interstate assignments to tasklets.

    A symbol assigned on an interstate edge stays a symbol if the structure of the graph is written in it (see
    :func:`structural_symbols`) or if it is boolean. A symbol also stays if it has a value on entry to the SDFG, or if
    no memlet can express what its assignment reads (see :func:`reads_single_elements`).

    :note: :class:`~dace.transformation.passes.scalar_to_symbol.ScalarToSymbolPromotion`, a part of simplification,
           promotes integer scalars and the scalars a condition reads again. Simplify before this pass.
    """

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.Symbols | ppl.Modifies.InterstateEdges))

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        """
        :param sdfg: The SDFG to modify, with its nested SDFGs.
        :return: The number of demoted symbols, or None if there were none.
        """
        demoted = 0
        for sd in sdfg.all_sdfgs_recursive():
            values = assigned_values(sd)
            if not values:
                continue
            defined_outside = sd.free_symbols if sd.parent_nsdfg_node is None else sd.parent_nsdfg_node.symbol_mapping
            structural = structural_symbols(sd)
            # Declared types win over inferred ones
            types = {**next(iter(sd.states())).defined_symbols(), **sd.symbols}
            for name, assigned in values.items():
                if name in structural or name in defined_outside or name in sd.arrays or name not in types:
                    continue
                if types[name] == dtypes.bool or all(is_boolean(value, sd) for value in assigned):
                    continue
                if not all(reads_single_elements(value, sd) for value in assigned):
                    continue
                demote_symbol(sd, name, types[name])
                demoted += 1
        return demoted or None

    def report(self, pass_retval: int) -> str:
        return f"Demoted {pass_retval} non-structural symbols to scalars."
