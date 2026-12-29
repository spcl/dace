# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Demotion of symbols that hold data to scalars."""

import ast
from typing import Any

from dace import data, dtypes, properties, symbolic, utils
from dace.frontend.python import astutils
from dace.memlet import Memlet
from dace.sdfg import SDFG, InterstateEdge, SDFGState, nodes
from dace.sdfg.graph import Edge
from dace.sdfg.replace import replace_in_codeblock, tokenize_cpp
from dace.sdfg.state import LoopRegion
from dace.subsets import Range
from dace.transformation import pass_pipeline as ppl
from dace.transformation.transformation import explicit_cf_compatible


def names_in_code(code: str | list[ast.AST]) -> set[str]:
    """Every identifier in ``code``. A string holds C++, which has no AST here."""
    if isinstance(code, str):
        return set(tokenize_cpp.findall(code))
    return {node.id for tree in code for node in ast.walk(tree) if isinstance(node, ast.Name)}


def names_in_subscripts(tree: ast.AST) -> set[str]:
    """The names that select an element in ``tree``, such as ``k`` in ``A[k] * z``."""
    return names_in_code([node.slice for node in ast.walk(tree) if isinstance(node, ast.Subscript)])


def names_outside_subscripts(tree: ast.AST) -> set[str]:
    """The names whose value ``tree`` computes with, such as ``A`` and ``z`` in ``A[k] * z``."""
    if isinstance(tree, ast.Name):
        return {tree.id}
    children = [tree.value] if isinstance(tree, ast.Subscript) else ast.iter_child_nodes(tree)
    return {name for child in children for name in names_outside_subscripts(child)}


def assigned_values(sdfg: SDFG) -> dict[str, list[ast.expr]]:
    """Every value the interstate edges of ``sdfg`` assign, by symbol."""
    values: dict[str, list[ast.expr]] = {}
    for edge in sdfg.all_interstate_edges():
        for name, value in edge.data.assignments.items():
            values.setdefault(name, []).append(ast.parse(value.strip(), mode="eval").body)
    return values


def symbols_defined_on_entry(sdfg: SDFG) -> set[str]:
    """The symbols that the caller or the parent of ``sdfg`` gives a value."""
    return sdfg.free_symbols if sdfg.parent_nsdfg_node is None else set(sdfg.parent_nsdfg_node.symbol_mapping)


def names_defined_by_scopes(sdfg: SDFG) -> set[str]:
    """The names that loops, maps and consume scopes define."""
    names = {region.loop_variable for region in sdfg.all_control_flow_regions() if isinstance(region, LoopRegion)}
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, nodes.EntryNode):
                names |= node.new_symbol_names(sdfg, state)
    return names


def tasklet_data_names(tasklet: nodes.Tasklet) -> set[str]:
    """The names, other than connectors, that ``tasklet`` computes with."""
    if tasklet.language is dtypes.Language.Python:
        return tasklet.free_symbols & {n for tree in tasklet.code.code for n in names_outside_subscripts(tree)}
    connectors = tasklet.in_connectors.keys() | tasklet.out_connectors.keys()
    return names_in_code(tasklet.code.as_string) - connectors - tasklet.ignored_symbols


def mapped_names(node: nodes.NestedSDFG, inner_symbols: set[str]) -> set[str]:
    """The names in the values that ``node`` maps to ``inner_symbols``."""
    values = [value for inner, value in node.symbol_mapping.items() if inner in inner_symbols]
    return {str(s) for value in values for s in symbolic.pystr_to_symbolic(value).free_symbols}


def structural_symbols(sdfg: SDFG) -> set[str]:
    """
    Collects the names used for control flow or symbolic access: in conditions, loops, shapes, map ranges, memlets,
    subscripts, library nodes, and the symbol mappings of nested SDFGs that use the mapped name in one of these ways.

    :param sdfg: The SDFG to scan. Of a nested SDFG only the symbol mapping counts.
    :return: The names that must stay symbols.
    """
    names = {str(s) for desc in sdfg.arrays.values() for s in desc.free_symbols}
    for region in sdfg.all_control_flow_regions():
        for code in region.get_meta_codeblocks():
            names |= names_in_code(code.code)
    for edge in sdfg.all_interstate_edges():
        names |= names_in_code(edge.data.condition.code)
    for values in assigned_values(sdfg).values():
        names |= {name for value in values for name in names_in_subscripts(value)}
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, nodes.NestedSDFG):
                names |= mapped_names(node, structural_symbols(node.sdfg) | assigned_values(node.sdfg).keys())
            elif not isinstance(node, nodes.Tasklet):
                names |= node.free_symbols
            elif node.language is dtypes.Language.Python:
                names |= {name for tree in node.code.code for name in names_in_subscripts(tree)}
        for edge in state.edges():
            names |= {str(s) for s in edge.data.free_symbols}
    return names


def data_symbols(sdfg: SDFG) -> set[str]:
    """
    Collects the names whose value ``sdfg`` computes with: in tasklets, on the right-hand side of interstate
    assignments, and in the symbol mappings of nested SDFGs that compute with the mapped name.

    Left out are names that a scope defines, and symbols that a shape uses if they have a value on entry and are also
    reassigned: no scalar holds their value everywhere.

    :param sdfg: The SDFG to scan. Of a nested SDFG only the symbol mapping counts.
    :return: The names whose readers can use a scalar instead, if one holds the value.
    """
    values = assigned_values(sdfg)
    names = {name for assigned in values.values() for value in assigned for name in names_outside_subscripts(value)}
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, nodes.Tasklet):
                names |= tasklet_data_names(node)
            elif isinstance(node, nodes.NestedSDFG):
                names |= mapped_names(node, data_symbols(node.sdfg))
    names -= names_defined_by_scopes(sdfg)
    reassigned_sizes = {str(s) for desc in sdfg.arrays.values() for s in desc.free_symbols} & values.keys()
    if reassigned_sizes:
        names -= reassigned_sizes & symbols_defined_on_entry(sdfg)
    return names


def is_container_read(value: ast.expr, sdfg: SDFG) -> bool:
    """Whether ``value`` is ``scalar`` or ``array[index]``, where the index reads no container."""
    if isinstance(value, ast.Subscript):
        return ast.unparse(value.value) in sdfg.arrays and not containers_in(value.slice, sdfg)
    if isinstance(value, (ast.Name, ast.Attribute)):
        return isinstance(sdfg.arrays.get(ast.unparse(value)), data.Scalar)
    return False


def containers_in(tree: ast.AST, sdfg: SDFG) -> set[str]:
    """The data containers, including structure members, that ``tree`` reads."""
    names = {ast.unparse(node) for node in ast.walk(tree) if isinstance(node, (ast.Name, ast.Attribute))}
    return {name for name in names if name in sdfg.arrays}


class ContainerReadsToConnectors(ast.NodeTransformer):
    """
    Replaces the container reads of an expression by connectors.

    The memlet of a read that the expression may skip, such as ``A[i]`` in ``i < n and A[i] > 0``, is dynamic: the
    tasklet then reads the element only where its code does, so no new access is out of bounds.
    """

    def __init__(self, sdfg: SDFG) -> None:
        self.sdfg = sdfg
        self.reads: dict[str, tuple[str, Memlet]] = {}  # Connector and memlet, by the expression read
        self.whole_arrays: set[str] = set()  # Connectors
        self.may_be_skipped = False

    def connect(self, expression: str, memlet: Memlet) -> ast.Name:
        memlet.dynamic = True
        connector, memlet = self.reads.setdefault(expression, (f"_in{len(self.reads)}", memlet))
        if not self.may_be_skipped:
            memlet.dynamic = False
        return ast.Name(id=connector, ctx=ast.Load())

    def connect_whole_array(self, name: str) -> ast.Name:
        desc = self.sdfg.arrays[name]
        if not isinstance(desc, data.Array):
            raise NotImplementedError(f'Cannot read "{name}" of type {type(desc).__name__} in a tasklet')
        connector = self.connect(name, Memlet.from_array(name, desc))
        self.whole_arrays.add(connector.id)
        return connector

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        name = ast.unparse(node.value)
        if name not in self.sdfg.arrays:
            return self.generic_visit(node)
        if containers_in(node.slice, self.sdfg):  # Only the tasklet can compute this index
            node.value = self.connect_whole_array(name)
            node.slice = self.visit(node.slice)
            return node
        _, element = astutils.subscript_to_slice(node, self.sdfg.arrays)
        return self.connect(ast.unparse(node), Memlet(data=name, subset=Range(element)))

    def visit_Name(self, node: ast.Name | ast.Attribute) -> ast.AST:
        name = ast.unparse(node)
        if name not in self.sdfg.arrays:
            return self.generic_visit(node)
        if isinstance(self.sdfg.arrays[name], data.Scalar):
            return self.connect(name, Memlet(data=name, subset="0"))
        return self.connect_whole_array(name)

    visit_Attribute = visit_Name

    def visit_skippable(self, node: ast.expr) -> ast.AST:
        outer, self.may_be_skipped = self.may_be_skipped, True
        result = self.visit(node)
        self.may_be_skipped = outer
        return result

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
        node.values = [self.visit(node.values[0]), *map(self.visit_skippable, node.values[1:])]
        return node

    def visit_IfExp(self, node: ast.IfExp) -> ast.AST:
        node.test = self.visit(node.test)
        node.body, node.orelse = self.visit_skippable(node.body), self.visit_skippable(node.orelse)
        return node


def add_assignment_tasklet(state: SDFGState, scalar: str, value: str) -> None:
    """Adds ``scalar = value``, taken from an interstate edge, to ``state``. The expression stays as written, because
    reordering it changes the rounding."""
    reads = ContainerReadsToConnectors(state.sdfg)
    code = ast.unparse(reads.visit(ast.parse(value.strip(), mode="eval")))
    inputs = {
        connector: dtypes.pointer(state.sdfg.arrays[memlet.data].dtype) if connector in reads.whole_arrays else None
        for connector, memlet in reads.reads.values()
    }
    tasklet = state.add_tasklet(f"assign_{scalar}", inputs, {"_out": None}, f"_out = {code}")
    accesses: dict[str, nodes.AccessNode] = {}
    for connector, memlet in reads.reads.values():
        if memlet.data not in accesses:
            accesses[memlet.data] = state.add_read(memlet.data)
        state.add_edge(accesses[memlet.data], None, tasklet, connector, memlet)
    state.add_edge(tasklet, "_out", state.add_write(scalar), None, Memlet(f"{scalar}[0]"))


def move_assignments_to_state(edge: Edge[InterstateEdge], scalars: dict[str, str], structural: set[str]) -> None:
    """
    Computes the assignments of ``edge`` to the keys of ``scalars`` in a new state, which runs only if the edge is
    taken. The edge after the state reads the scalars that ``structural`` symbols need and keeps the other assignments.
    """
    region = edge.src.parent_graph
    state = region.add_state("compute_symbols")
    assignments = edge.data.assignments
    edge.data.assignments = {}
    region.remove_edge(edge)
    region.add_edge(edge.src, state, edge.data)
    after: dict[str, str] = {}
    for name, value in assignments.items():
        if name in scalars:
            add_assignment_tasklet(state, scalars[name], value)
        if name not in scalars or name in structural:
            after[name] = scalars.get(name, value)
    region.add_edge(state, edge.dst, InterstateEdge(assignments=after))


def add_scalar_for_symbol(sdfg: SDFG, name: str, dtype: dtypes.typeclass, structural: set[str], transient: bool) -> str:
    """Adds the scalar that holds the value of the symbol ``name``. It replaces a symbol that is not structural."""
    if name not in structural:
        if name in sdfg.symbols:
            sdfg.remove_symbol(name)
        sdfg.add_scalar(name, dtype, transient=transient)
        return name
    scalar, _ = sdfg.add_scalar(f"{name}_value", dtype, transient=transient, find_new_name=True)
    return scalar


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


def read_scalar_in_tasklet(
    state: SDFGState, tasklet: nodes.Tasklet, name: str, scalar: str, scope: nodes.EntryNode | None
) -> None:
    """Replaces the symbol ``name`` in ``tasklet``, which is in ``scope``, by a connector that reads ``scalar``."""
    if name not in tasklet_data_names(tasklet):
        return
    connector = utils.find_new_name(f"_in_{name}", tasklet.in_connectors.keys() | tasklet.out_connectors.keys())
    replace_in_codeblock(tasklet.code, {name: connector}, tasklet, state.sdfg)
    connect_scalar(state, scalar, tasklet, connector, scope)


def read_scalar_in_nested_sdfg(state: SDFGState, node: nodes.NestedSDFG, name: str, scalar: str) -> None:
    """Passes every symbol that ``node`` computes with, and maps to an expression of ``name``, as an input scalar."""
    sdfg = state.sdfg
    scope = state.entry_node(node)
    for inner, value in list(node.symbol_mapping.items()):
        if name not in mapped_names(node, {inner}) or inner not in data_symbols(node.sdfg):
            continue
        dtype = node.sdfg.symbols[inner]
        connector = add_scalar_for_symbol(node.sdfg, inner, dtype, structural_symbols(node.sdfg), transient=False)
        read_symbol_from_scalar(node.sdfg, inner, connector)
        expr = symbolic.pystr_to_symbolic(value)
        if str(expr) == name and dtype == sdfg.arrays[scalar].dtype:
            connect_scalar(state, scalar, node, connector, scope)
            continue
        # A connector carries a container, so a tasklet computes the expression first
        argument, _ = sdfg.add_scalar(f"{inner}_arg", dtype, transient=True, find_new_name=True)
        tasklet = state.add_tasklet(argument, {}, {"_out": None}, f"_out = {symbolic.symstr(expr)}")
        read_scalar_in_tasklet(state, tasklet, name, scalar, scope)
        access = state.add_access(argument)
        state.add_edge(tasklet, "_out", access, None, Memlet(f"{argument}[0]"))
        node.add_in_connector(connector)
        state.add_edge(access, None, node, connector, Memlet(f"{argument}[0]"))


def read_symbol_from_scalar(sdfg: SDFG, name: str, scalar: str) -> None:
    """Makes every tasklet and nested SDFG that computes with the symbol ``name`` read ``scalar`` instead."""
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, nodes.Tasklet):
                read_scalar_in_tasklet(state, node, name, scalar, state.entry_node(node))
            elif isinstance(node, nodes.NestedSDFG):
                read_scalar_in_nested_sdfg(state, node, name, scalar)


def separate_entry_value(sdfg: SDFG, name: str) -> None:
    """Gives the symbol ``name`` a new name in ``sdfg``, and assigns it the value that ``name`` has on entry."""
    dtype = sdfg.symbols[name]
    current = sdfg.find_new_symbol(name)
    sdfg.replace(name, current)
    sdfg.add_symbol(name, dtype)
    sdfg.add_state_before(sdfg.start_block, "entry_value", is_start_block=True, assignments={current: name})


@properties.make_properties
@explicit_cf_compatible
class DemoteNonStructuralSymbols(ppl.Pass):
    """
    Demotes symbols that hold data to scalars, and moves computation from interstate edges to tasklets.

    After the pass:

    * A symbol assigned on interstate edges and used only for control flow or symbolic access (see
      :func:`structural_symbols`) is still a symbol. If a tasklet computes with its value, the tasklet reads a scalar.
      A symbol that is only computed with no longer exists.
    * Every assignment on an interstate edge is ``symbol = scalar`` or ``symbol = array[index]``. A tasklet computes
      any other value, also a constant or a copy of a symbol, in a state before the assignment.

    Conditions and the statements of loops do not change. Symbols that no interstate edge assigns (arguments, loop
    variables and map parameters) stay symbols, also where a tasklet computes with them.

    :note: Run this pass after simplification and directly before the pass that needs the data flow, such as automatic
           differentiation. :class:`~dace.transformation.passes.scalar_to_symbol.ScalarToSymbolPromotion`, a part of
           simplification, promotes the scalars again, so do not simplify in between.
    """

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.Symbols | ppl.Modifies.InterstateEdges | ppl.Modifies.Tasklets))

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        """
        :param sdfg: The SDFG to modify, with its nested SDFGs.
        :return: The number of symbols whose value a scalar now holds, or None if there are none.
        """
        # Nested SDFGs first: their tasklets, including new ones, then tell which mapped symbols are data
        return sum(self.demote_in(sd) for sd in reversed(list(sdfg.all_sdfgs_recursive()))) or None

    def demote_in(self, sdfg: SDFG) -> int:
        """Runs the pass on ``sdfg`` without its nested SDFGs, whose symbol mappings and inputs it may change."""
        reassigned_data = data_symbols(sdfg) & assigned_values(sdfg).keys()
        if reassigned_data:
            for name in sorted(reassigned_data & symbols_defined_on_entry(sdfg)):
                separate_entry_value(sdfg, name)

        used_as_data = data_symbols(sdfg)
        to_scalar = [
            name
            for name, values in assigned_values(sdfg).items()
            if name in used_as_data or not all(is_container_read(value, sdfg) for value in values)
        ]
        if not to_scalar:
            return 0
        structural = structural_symbols(sdfg) | (set(to_scalar) - used_as_data)
        # Declared types win over inferred ones
        types = {**next(iter(sdfg.states())).defined_symbols(), **sdfg.symbols}
        scalars = {
            name: add_scalar_for_symbol(sdfg, name, types[name], structural, transient=True) for name in to_scalar
        }
        for edge in list(sdfg.all_interstate_edges()):
            if edge.data.assignments.keys() & scalars.keys():
                move_assignments_to_state(edge, scalars, structural)
        for name in to_scalar:
            if name in used_as_data:
                read_symbol_from_scalar(sdfg, name, scalars[name])
        return len(to_scalar)

    def report(self, pass_retval: int) -> str:
        return f"Moved the values of {pass_retval} symbols to scalars."
