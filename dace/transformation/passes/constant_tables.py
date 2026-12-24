# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Constant lookup tables: fold each table filled once with literals into an SDFG constant, then read every constant
table as the values it holds.

Folding (CloudSC's ``iphase[0:5] = 1, 2, 1, 2, 0``): a transient array of constant shape whose every element is written
exactly once, by an input-less tasklet assigning a literal, in one state, and that nothing else writes, becomes an SDFG
constant and its fill goes. Host code and every kernel then read the same constant array, which needs no placement.

Reading: a table read at a loop's iterator reads as data, so an index taken from it proves nothing: lulesh's face loop
``for i in range(4): pf[:, corners[i]] += area`` over ``corners = {0, 4, 5, 1}`` stays a sequential loop forking one
thread team per corner, and the ``area`` it adds cannot fuse with the corner updates. Every table reads as its values:

1. An affine table (``np.arange(3)``, ``a * k + b`` at every ``k``) reads as that line at any index: the loop stays
   rolled and indexes directly. So does a read at a literal index: the element.
2. A loop of a few constant trips reading any other table at its iterator unrolls, and each copy reads its element:
   the corners become the literals ``0, 4, 5, 1``, four independent updates of distinct elements.
3. A top-level map dimension of a few constant trips reading such a table at its parameter unrolls the same way
   (``out[:] = idx[:, None] + offsets[None, :]`` over ``offsets = {0, 4, 5}``): the dimension is split off the map
   and replicated, and each copy reads its element.

What remains holds no table read, so dependence analysis, fusion and LoopToMap see plain indices; a table nothing
reads any more is removed, so the unit declares no dead ``constexpr`` array.
"""

import ast
import re
from typing import Any

import numpy as np
from ordered_set import OrderedSet

from dace import data, dtypes, properties, symbolic
from dace.memlet import Memlet
from dace.sdfg import SDFG, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow.map_unroll import MapUnroll
from dace.transformation.helpers import extract_map_dims
from dace.transformation.passes.analysis.analysis import left_undefined, stores_undefined
from dace.transformation.passes.parallelization_prep import DEFAULT_UNROLL_LIMIT, ShortLoopUnroll
from dace.transformation.passes.undefined_stores import drop_undefined_store
from dace.transformation.transformation import explicit_cf_compatible

#: Per table: the state that fills it, and the fill tasklets with the index and value each writes.
Fill = tuple[SDFGState, dict[nodes.Tasklet, tuple[int, object]]]


def integer_tables(sdfg: SDFG) -> OrderedSet[str]:
    """The 1-D integer constants of ``sdfg``: the tables a read can replace by values."""
    return OrderedSet(
        name
        for name, value in sdfg.constants.items()
        if np.ndim(value) == 1 and np.issubdtype(np.asarray(value).dtype, np.integer)
    )


def lookup_tables(sdfg: SDFG) -> OrderedSet[str]:
    """The integer tables of ``sdfg`` that are not affine: reading one at a symbol reads data."""
    return OrderedSet(name for name in integer_tables(sdfg) if affine_table(np.asarray(sdfg.constants[name])) is None)


@properties.make_properties
@explicit_cf_compatible
class ConstantTables(ppl.Pass):
    """Fold the tables filled once with literals (module docstring), then, when ``expand`` is set, read every constant
    table as its values."""

    CATEGORY: str = "Canonicalization"

    expand = properties.Property(dtype=bool, default=True, desc="Read the constant tables as values after folding.")

    def __init__(self, expand: bool = True) -> None:
        super().__init__()
        self.expand = expand

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> set:
        return set()

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> OrderedSet[str] | None:
        """:return: the names of the folded tables (none when only reads changed), or None if nothing changed."""
        folded = fold_literal_fills(sdfg)
        expanded = expand_tables(sdfg) if self.expand else 0
        return OrderedSet(folded) if folded or expanded else None


def fold_literal_fills(sdfg: SDFG) -> list[str]:
    """Turn every table of :func:`literal_fills` into an SDFG constant and remove its fill.
    :return: the names of the folded tables."""
    fills = literal_fills(sdfg)
    for name, (state, writes) in fills.items():
        desc = sdfg.arrays[name]
        values = np.zeros(int(desc.total_size), dtype=desc.dtype.type)
        for index, value in writes.values():
            values[index] = value
        shape = tuple(int(extent) for extent in desc.shape)
        sdfg.add_constant(name, values.reshape(shape) if len(shape) > 1 else values, desc)
        for tasklet in writes:
            targets = [edge.dst for edge in state.out_edges(tasklet)]
            state.remove_node(tasklet)
            state.remove_nodes_from([target for target in targets if state.degree(target) == 0])
    for state in sdfg.states() if fills else ():
        for node in [node for node in state.nodes() if stores_undefined(state, node)]:
            if any(edge.data.data in fills for edge in state.out_edges(node)):
                drop_undefined_store(state, node)
    return list(fills)


def expand_tables(sdfg: SDFG) -> int:
    """Read the tables as their values (module docstring): reads first, then the unrolls reading a table at an
    iterator, whose copies read again, then the guards.
    :return: the number of rewrites and unrolls."""
    changed = read_constant_tables(sdfg) + read_constant_table_memlets(sdfg)
    unrolled = (TableLoopUnroll().apply_pass(sdfg, {}) or 0) + unroll_table_maps(sdfg)
    if unrolled:
        changed += unrolled + read_constant_tables(sdfg) + read_constant_table_memlets(sdfg)
        changed += read_constant_table_guards(sdfg)
    if changed:
        changed += drop_unread_tables(sdfg)
    return changed


def read_constant_tables(sdfg: SDFG) -> int:
    """Write each read of a 1-D integer constant on an interstate edge as its value, so that a symbol taken from a table
    is a number or an expression of its index: lulesh's face corners index the arrays they select, and a symbolic index
    proves nothing disjoint. A literal index reads the element; an affine table (``np.arange(3)``) reads as its line.
    :return: the number of assignments rewritten."""
    rewritten = 0
    for nsdfg in sdfg.all_sdfgs_recursive():
        tables = integer_tables(nsdfg)
        if not tables:
            continue
        for edge in nsdfg.all_interstate_edges():
            for name, value in edge.data.assignments.items():
                if any(table in value for table in tables):
                    parsed = ast.parse(value, mode="eval")
                    written = ast.unparse(parsed)
                    read = ast.unparse(ConstantReads(nsdfg, tables).visit(parsed))
                    if read != written:
                        edge.data.assignments[name] = read
                        rewritten += 1
    return rewritten


def affine_table(values: np.ndarray) -> tuple[int, int] | None:
    """``(a, b)`` when the integer table ``values`` is ``a * k + b`` at every index ``k``, else None."""
    if values.ndim != 1 or values.size == 0 or not np.issubdtype(values.dtype, np.integer):
        return None
    b = int(values[0])
    a = int(values[1]) - b if values.size > 1 else 0
    return (a, b) if all(int(v) == a * k + b for k, v in enumerate(values)) else None


def table_read(sdfg: SDFG, table: str, index: ast.expr) -> ast.expr | None:
    """The value of ``table[index]`` as an expression: the element at a literal index, the line of an affine table at
    any index. An index outside the table reads nothing defined, so the line serves every index."""
    values = np.asarray(sdfg.constants[table])
    literal = (ast.Constant, ast.BinOp, ast.UnaryOp, ast.operator, ast.unaryop)
    if not isinstance(index, ast.Constant) and all(isinstance(n, literal) for n in ast.walk(index)):
        folded = symbolic.pystr_to_symbolic(ast.unparse(index))
        if folded.is_Integer:  # an unrolled copy reads ``iphase[4 - 1]``
            index = ast.Constant(int(folded))
    if isinstance(index, ast.Constant) and isinstance(index.value, int) and -values.size <= index.value < values.size:
        return ast.Constant(values[index.value].item())
    line = affine_table(values)
    if line is None:
        return None
    a, b = line
    term = index if a == 1 else ast.BinOp(ast.Constant(a), ast.Mult(), index)
    return term if b == 0 else ast.BinOp(term, ast.Add(), ast.Constant(b))


class ConstantReads(ast.NodeTransformer):
    """Replace ``table[index]`` by its value (:func:`table_read`), for ``tables`` among ``sdfg``'s constants."""

    def __init__(self, sdfg: SDFG, tables: set[str]) -> None:
        self.sdfg = sdfg
        self.tables = tables

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        self.generic_visit(node)
        if not isinstance(node.value, ast.Name) or node.value.id not in self.tables:
            return node
        value = table_read(self.sdfg, node.value.id, node.slice)
        return node if value is None else value


class NameValues(ast.NodeTransformer):
    """Replace each name of ``values`` by its expression."""

    def __init__(self, values: dict[str, ast.expr]) -> None:
        self.values = values

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id in self.values and isinstance(node.ctx, ast.Load):
            return self.values[node.id]
        return node


CONSTANT_EXPRESSION = (
    ast.Constant,
    ast.Compare,
    ast.BoolOp,
    ast.UnaryOp,
    ast.BinOp,
    ast.cmpop,
    ast.boolop,
    ast.unaryop,
    ast.operator,
)


class DecidedConditions(ast.NodeTransformer):
    """Write what literals alone decide: a comparison of literals, an ``and`` with a false term, an ``or`` with a true
    one. A term that decides nothing goes when the others are truth values already."""

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        self.generic_visit(node)
        if not all(isinstance(n, CONSTANT_EXPRESSION) for n in ast.walk(node)):
            return node
        try:
            return ast.Constant(
                bool(eval(compile(ast.fix_missing_locations(ast.Expression(node)), "<constant>", "eval")))
            )
        except (ArithmeticError, TypeError):
            return node

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
        self.generic_visit(node)
        decisive = isinstance(node.op, ast.Or)
        literals = [term for term in node.values if isinstance(term, ast.Constant)]
        if any(bool(term.value) is decisive for term in literals):
            return ast.Constant(decisive)
        rest = [term for term in node.values if not isinstance(term, ast.Constant)]
        if not literals or not all(
            isinstance(term, (ast.Compare, ast.BoolOp))
            or (isinstance(term, ast.UnaryOp) and isinstance(term.op, ast.Not))
            for term in rest
        ):
            return node
        if not rest:
            return ast.Constant(not decisive)
        return rest[0] if len(rest) == 1 else ast.BoolOp(node.op, rest)


def disconnect(state: SDFGState, edge: MultiConnectorEdge) -> None:
    """Remove the input ``edge`` of a tasklet with its path; a tasklet left without inputs stays in its scope."""
    tasklet, entry = edge.dst, state.entry_node(edge.dst)
    sdutil.remove_edge_and_dangling_path(state, edge)
    tasklet.remove_in_connector(edge.dst_conn)
    if entry is not None and state.in_degree(tasklet) == 0:
        state.add_nedge(entry, tasklet, Memlet())


def read_constant_table_memlets(sdfg: SDFG) -> int:
    """Write each one-element read of a 1-D integer constant into a Python tasklet as its value (:func:`table_read`):
    cp2k's ``__in2 = tmp1[j]`` over ``tmp1 = np.arange(3)`` becomes ``j``, and a literal index its element. A condition
    the value decides folds (CloudSC's ``not llfall[4] and iphase[4] > 0`` is false), and what it no longer reads goes.
    :return: the number of reads rewritten."""
    rewritten = 0
    for nsdfg in sdfg.all_sdfgs_recursive():
        tables = integer_tables(nsdfg)
        if not tables:
            continue
        for state in nsdfg.states():
            for edge in list(state.edges()):
                tasklet = edge.dst
                if edge.data.data not in tables or not isinstance(tasklet, nodes.Tasklet):
                    continue
                if edge.dst_conn not in tasklet.in_connectors:  # an ordering edge, or an input folded away above
                    continue
                if tasklet.language != dtypes.Language.Python or edge.data.subset.num_elements() != 1:
                    continue
                index = ast.parse(symbolic.symstr(edge.data.subset.min_element()[0]), mode="eval").body
                value = table_read(nsdfg, edge.data.data, index)
                if value is None:
                    continue
                code = NameValues({edge.dst_conn: value}).visit(ast.parse(tasklet.code.as_string))
                code = DecidedConditions().visit(code)
                tasklet.code.as_string = ast.unparse(code)
                read = {n.id for n in ast.walk(code) if isinstance(n, ast.Name)}
                # The value replaces its own read; a condition it decides leaves the other operands unread
                for feed in list(state.in_edges(tasklet)):
                    if feed.dst_conn is not None and feed.dst_conn not in read:
                        disconnect(state, feed)
                rewritten += 1
    return rewritten


def constant_assignment(code: str, dtype: dtypes.typeclass) -> Any | None:
    """The value a scalar of ``dtype`` holds after a tasklet ``__out = <expression of literals>`` (``__out = (0 == 2)``),
    ``None`` for any other code and for an expression without a value (``1 // 0``)."""
    try:
        (statement,) = ast.parse(code.strip()).body
    except (SyntaxError, ValueError):
        return None
    if not isinstance(statement, ast.Assign) or not all(
        isinstance(n, CONSTANT_EXPRESSION) for n in ast.walk(statement.value)
    ):
        return None
    try:
        return dtype.type(eval(compile(ast.Expression(statement.value), "<constant>", "eval"))).item()
    except (ArithmeticError, TypeError, ValueError):
        return None


def copied_table_element(state: SDFGState, name: str, tables: OrderedSet[str]) -> tuple[bool, Any | None]:
    """Whether ``state`` writes the scalar ``name``, and the value it holds there when that one write is a copy of a
    1-D integer constant at a literal index (``iphase[4] -> iphase_index_3``) or an input-less tasklet of literals
    (``__out = (0 == 2)``, a comparison of a table element the reads above folded)."""
    writes = [edge for node in state.data_nodes() if node.data == name for edge in state.in_edges(node)]
    if not writes:
        return False, None
    edge = writes[0]
    if len(writes) != 1:
        return True, None
    if (
        isinstance(edge.src, nodes.Tasklet)
        and not state.in_degree(edge.src)
        and edge.src.language == dtypes.Language.Python
    ):
        return True, constant_assignment(edge.src.code.as_string, state.sdfg.arrays[name].dtype)
    # The canonical form spells a one-element copy as a ``__out = __in`` tasklet
    if isinstance(edge.src, nodes.Tasklet) and edge.src.code.as_string.strip() == "__out = __in":
        feeds = state.in_edges(edge.src)
        edge = feeds[0] if len(feeds) == 1 else edge
    if not isinstance(edge.src, nodes.AccessNode) or edge.src.data not in tables:
        return True, None
    # The memlet may name either end: the table's element is the source subset.
    read = edge.data.get_src_subset(edge, state)
    index = read.min_element()[0] if read is not None and read.num_elements() == 1 else None
    if index is None or not symbolic.pystr_to_symbolic(symbolic.symstr(index)).is_Integer:
        return True, None
    value = table_read(state.sdfg, edge.src.data, ast.Constant(int(index)))
    return True, value.value if isinstance(value, ast.Constant) else None


def guard_table_element(region: Any, block: ConditionalBlock, name: str, tables: OrderedSet[str]) -> Any | None:
    """The table element the scalar or symbol ``name`` holds when ``block`` runs: on the one path into it, the nearest
    writer must be a copy of a constant at a literal index, or an interstate edge assigning literals."""
    seen: OrderedSet[Any] = OrderedSet()
    before = region.in_edges(block)
    while len(before) == 1:
        state, assignments = before[0].src, before[0].data.assignments
        if name in assignments:
            dtype = region.sdfg.symbols.get(name)
            return None if dtype is None else constant_assignment(f"{name} = {assignments[name]}", dtype)
        if not isinstance(state, SDFGState) or state in seen:
            return None
        seen.add(state)
        writes, value = copied_table_element(state, name, tables)
        if writes:
            return value
        before = region.in_edges(state)
    return None


def read_constant_table_guards(sdfg: SDFG) -> int:
    """Write each branch condition reading a scalar or symbol that the one path into the branch set from a 1-D integer
    constant at a literal index as that element. An unrolled species loop indexes with ``imelt[4]``, which folds to
    ``-99``, under ``if iphase[4] == 2``, read through a copy: with the guard read too (``0 == 2``) the dead copy falls
    away instead of indexing out of bounds.
    :return: the number of conditions rewritten."""
    rewritten = 0
    for region in sdfg.all_control_flow_regions(recursive=True):
        tables = integer_tables(region.sdfg)
        if not tables:
            continue
        for block in region.nodes():
            if not isinstance(block, ConditionalBlock):
                continue
            for index, (condition, branch) in enumerate(block.branches):
                if condition is None:
                    continue
                code = ast.parse(condition.as_string, mode="eval")
                names = dict.fromkeys(n.id for n in ast.walk(code) if isinstance(n, ast.Name))
                values = {name: guard_table_element(region, block, name, tables) for name in names}
                values = {name: ast.Constant(value) for name, value in values.items() if value is not None}
                if not values:
                    continue
                folded = NameValues(values).visit(code)
                block.branches[index] = (properties.CodeBlock(ast.unparse(folded)), branch)
                rewritten += 1
    return rewritten


def literal_fills(sdfg: SDFG) -> dict[str, Fill]:
    """Transient tables of constant shape whose every element is written once, by a tasklet assigning a literal, in one state, and
    that nothing else writes."""
    fills: dict[str, Fill] = {}
    refused: OrderedSet[str] = OrderedSet(sdfg.constants)
    for state in sdfg.states():
        for node in state.data_nodes():
            desc = sdfg.arrays[node.data]
            if type(desc) is not data.Array or not desc.transient or symbolic.issymbolic(desc.total_size):
                continue
            for edge in state.in_edges(node):
                # ``corners = np.empty(4)`` in a loop body, ahead of the literals
                if stores_undefined(state, edge.src):
                    continue
                write = literal_write(state, edge, tuple(int(extent) for extent in desc.shape))
                owner = fills.setdefault(node.data, (state, {}))[0]
                if write is None or owner is not state:
                    refused.add(node.data)
                else:
                    fills[node.data][1][edge.src] = write
    return {
        name: fill
        for name, fill in fills.items()
        if name not in refused
        and not symbolic.issymbolic(sdfg.arrays[name].total_size)
        and sorted(write[0] for write in fill[1].values()) == list(range(int(sdfg.arrays[name].total_size)))
    }


def literal_write(state: SDFGState, edge, shape: tuple[int, ...]) -> tuple[int, object] | None:
    """``(flat row-major index, value)`` when ``edge`` comes from an input-less tasklet assigning a literal to one
    element of a table of ``shape``."""
    tasklet = edge.src
    if not isinstance(tasklet, nodes.Tasklet) or state.out_degree(tasklet) != 1:
        return None
    # Only a store that leaves the table undefined may run ahead of it, and it goes with the fill
    if any(
        not order.data.is_empty()
        or not isinstance(order.src, nodes.AccessNode)
        or order.src.data != edge.data.data
        or not left_undefined(state, order.src)
        for order in state.in_edges(tasklet)
    ):
        return None
    if edge.data.subset is None or edge.data.subset.num_elements() != 1:
        return None
    element = edge.data.subset.min_element()
    if len(element) != len(shape) or any(symbolic.issymbolic(i) for i in element):
        return None
    position = tuple(int(i) for i in element)
    if any(not 0 <= i < extent for i, extent in zip(position, shape)):
        return None
    index = int(np.ravel_multi_index(position, shape))
    try:
        (statement,) = ast.parse(tasklet.code.as_string.strip()).body
        if not isinstance(statement, ast.Assign):
            return None
        value = ast.literal_eval(statement.value)
    except (SyntaxError, ValueError, TypeError):
        return None
    return index, value


def reads_table_at(region: ControlFlowRegion, sdfg: SDFG, names: OrderedSet[str]) -> bool:
    """Whether ``region`` reads a lookup table of ``sdfg`` at an index naming one of ``names``, through an interstate
    assignment, a memlet, or a nested SDFG that receives one of ``names``."""
    tables = lookup_tables(sdfg)
    for edge in region.all_interstate_edges(recursive=True):
        for value in edge.data.assignments.values():
            if any(f"{table}[" in value for table in tables) and names & OrderedSet(
                symbolic.free_symbols_and_functions(value)
            ):
                return True
    for state in (b for b in region.all_control_flow_blocks(recursive=True) if isinstance(b, SDFGState)):
        for edge in state.edges():
            if edge.data.data in tables and names & OrderedSet(str(s) for s in edge.data.subset.free_symbols):
                return True
        for node in state.nodes():
            if isinstance(node, nodes.NestedSDFG):
                inner = OrderedSet(
                    k
                    for k, v in node.symbol_mapping.items()
                    if names & OrderedSet(str(s) for s in symbolic.pystr_to_symbolic(v).free_symbols)
                )
                if inner and reads_table_at(node.sdfg, node.sdfg, inner):
                    return True
    return False


def mentions(sdfg: SDFG, name: str) -> bool:
    """Whether anything in ``sdfg`` or an SDFG it nests names ``name``: an access node, a tasklet, an interstate edge,
    a loop header, a branch condition or a symbol mapping."""
    word = re.compile(rf"\b{re.escape(name)}\b")
    for nested in sdfg.all_sdfgs_recursive():
        for node, owner in nested.all_nodes_recursive():
            if isinstance(node, nodes.AccessNode) and node.data == name:
                return True
            if isinstance(node, nodes.Tasklet) and word.search(node.code.as_string):
                return True
            if isinstance(node, nodes.NestedSDFG) and any(word.search(str(v)) for v in node.symbol_mapping.values()):
                return True
        for edge in nested.all_interstate_edges(recursive=True):
            texts = [edge.data.condition.as_string, *edge.data.assignments.values()]
            if any(word.search(text) for text in texts):
                return True
        for region in nested.all_control_flow_regions(recursive=True):
            if isinstance(region, LoopRegion):
                texts = [region.init_statement, region.loop_condition, region.update_statement]
                if any(code is not None and word.search(code.as_string) for code in texts):
                    return True
            if isinstance(region, ConditionalBlock):
                if any(
                    condition is not None and word.search(condition.as_string) for condition, branch in region.branches
                ):
                    return True
    return False


def drop_unread_tables(sdfg: SDFG) -> int:
    """Remove every 1-D integer constant nothing reads any more, from ``sdfg`` and every SDFG it nests.
    :return: the number of tables removed."""
    dropped = 0
    for name in integer_tables(sdfg):
        if mentions(sdfg, name):
            continue
        for nested in sdfg.all_sdfgs_recursive():
            nested.constants_prop.pop(name, None)
            if name in nested.arrays:
                nested.remove_data(name, validate=False)
        dropped += 1
    return dropped


class TableLoopUnroll(ShortLoopUnroll):
    """``ShortLoopUnroll`` restricted to loops reading a lookup table at their iterator (module docstring, 2)."""

    def eligible(self, loop: LoopRegion, sdfg: SDFG, trips: dict[LoopRegion, int | None]) -> bool:
        return reads_table_at(loop, loop.sdfg, OrderedSet([loop.loop_variable])) and super().eligible(loop, sdfg, trips)


def table_dims(state: SDFGState, entry: nodes.MapEntry, tables: OrderedSet[str]) -> list[int]:
    """The dimensions of ``entry``'s map of at most :data:`DEFAULT_UNROLL_LIMIT` constant trips at whose parameter a memlet in its scope
    reads one of ``tables``."""
    read: OrderedSet[str] = OrderedSet()
    for edge in state.scope_subgraph(entry).edges():
        if edge.data.data in tables:
            read |= OrderedSet(str(s) for s in edge.data.subset.free_symbols)
    dims = []
    for dim, (param, size) in enumerate(zip(entry.map.params, entry.map.range.size_exact())):
        if param not in read:
            continue
        try:
            trips = int(symbolic.evaluate(size, state.sdfg.constants))
        except TypeError:
            continue  # not a constant extent
        if 0 < trips <= DEFAULT_UNROLL_LIMIT:
            dims.append(dim)
    return dims


def unroll_table_maps(sdfg: SDFG) -> int:
    """Rule 3 of the module docstring: split off and unroll every top-level map dimension reading a lookup table.
    shortcut: top-level maps only (``MapUnroll``'s pattern); a map nested in another map stays rolled.
    :return: the number of maps unrolled."""
    unrolled = 0
    for nested in sdfg.all_sdfgs_recursive():
        tables = lookup_tables(nested)
        if not tables:
            continue
        for state in nested.states():
            refused: list[nodes.MapEntry] = []
            while True:  # an unroll replaces the scope's nodes, so every round scans the state afresh
                scopes = state.scope_dict()
                candidates = [
                    (n, dims)
                    for n in state.nodes()
                    if isinstance(n, nodes.MapEntry) and scopes[n] is None and n not in refused
                    for dims in [table_dims(state, n, tables)]
                    if dims
                ]
                if not candidates:
                    break
                entry, dims = candidates[0]
                if entry.map.schedule in dtypes.GPU_SCHEDULES:  # MapUnroll's refusal, judged before the split
                    refused.append(entry)
                    continue
                if len(dims) < len(entry.map.params):
                    entry, extracted = extract_map_dims(nested, entry, dims)
                if not MapUnroll.can_be_applied_to(nested, map_entry=entry):
                    refused.append(entry)
                    continue
                MapUnroll.apply_to(nested, map_entry=entry, verify=False, annotate=False)
                unrolled += 1
    return unrolled


__all__ = ["ConstantTables"]
