# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Fold literal-filled tables into SDFG constants."""

import ast
from typing import Any

import numpy as np

from dace import data, dtypes, properties, symbolic
from dace.ordered import OrderedSet
from dace.sdfg import SDFG, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.state import ConditionalBlock, SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation

#: Per table: the state that fills it, and the fill tasklets with the index and value each writes.
Fill = tuple[SDFGState, dict[nodes.Tasklet, tuple[int, object]]]


@properties.make_properties
@transformation.explicit_cf_compatible
class FoldConstantTables(ppl.Pass):
    """Replace each table filled once with literals (CloudSC's ``iphase[0:5] = 1, 2, 1, 2, 0``) by an SDFG constant,
    removing the fill. Host code and every kernel then read the same constant array, which needs no placement.

    Only a transient array of constant shape qualifies whose every element is written exactly once, by an input-less tasklet
    assigning a literal, in one state, and that nothing else writes. A loop around that state rewrites the same values.
    """

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Descriptors | ppl.Modifies.Nodes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & ppl.Modifies.Nodes)

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> OrderedSet[str] | None:
        """:return: the names of the folded tables, or None if there is none."""
        folded = literal_fills(sdfg)
        for name, (state, writes) in folded.items():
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
        return OrderedSet(folded) or None


def read_constant_tables(sdfg: SDFG) -> int:
    """Write each read of a 1-D constant on an interstate edge as its value, so that a symbol taken from a table is a
    number or an expression of its index: lulesh's face corners index the arrays they select, and a symbolic index
    proves nothing disjoint. A literal index reads the element; an affine table (``np.arange(3)``) reads as its line.
    :return: the number of assignments rewritten."""
    rewritten = 0
    for nsdfg in sdfg.all_sdfgs_recursive():
        tables = {name for name, value in nsdfg.constants.items() if np.ndim(value) == 1}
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


class ConnectorValue(ast.NodeTransformer):
    """Replace the name ``connector`` by ``value`` in a tasklet's code."""

    def __init__(self, connector: str, value: ast.expr) -> None:
        self.connector = connector
        self.value = value

    def visit_Name(self, node: ast.Name) -> ast.AST:
        return self.value if node.id == self.connector and isinstance(node.ctx, ast.Load) else node


def read_constant_table_memlets(sdfg: SDFG) -> int:
    """Write each one-element read of a 1-D integer constant into a Python tasklet as its value (:func:`table_read`):
    cp2k's ``__in2 = tmp1[j]`` over ``tmp1 = np.arange(3)`` becomes ``j``, and a literal index its element.
    :return: the number of reads rewritten."""
    rewritten = 0
    for nsdfg in sdfg.all_sdfgs_recursive():
        tables = {
            name
            for name, value in nsdfg.constants.items()
            if np.ndim(value) == 1 and np.issubdtype(np.asarray(value).dtype, np.integer) and name in nsdfg.arrays
        }
        if not tables:
            continue
        for state in nsdfg.states():
            for edge in list(state.edges()):
                tasklet = edge.dst
                if edge.data.data not in tables or not isinstance(tasklet, nodes.Tasklet) or edge.dst_conn is None:
                    continue
                if tasklet.language != dtypes.Language.Python or edge.data.subset.num_elements() != 1:
                    continue
                index = ast.parse(symbolic.symstr(edge.data.subset.min_element()[0]), mode="eval").body
                value = table_read(nsdfg, edge.data.data, index)
                if value is None:
                    continue
                code = ast.parse(tasklet.code.as_string)
                tasklet.code.as_string = ast.unparse(ConnectorValue(edge.dst_conn, value).visit(code))
                connector = edge.dst_conn
                sdutil.remove_edge_and_dangling_path(state, edge)
                tasklet.remove_in_connector(connector)
                rewritten += 1
    return rewritten


def copied_table_element(state: SDFGState, name: str, tables: OrderedSet[str]) -> tuple[bool, Any | None]:
    """Whether ``state`` writes the scalar ``name``, and the element it copies there when that one write is a copy of a
    1-D integer constant at a literal index (``iphase[4] -> iphase_index_3``)."""
    writes = [edge for node in state.data_nodes() if node.data == name for edge in state.in_edges(node)]
    if not writes:
        return False, None
    edge = writes[0]
    if len(writes) != 1:
        return True, None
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
    """The table element the scalar ``name`` holds when ``block`` runs: the states on the one path into it, the
    nearest writer first, must end in a copy of a constant at a literal index."""
    seen: OrderedSet[Any] = OrderedSet()
    before = region.predecessors(block)
    while len(before) == 1 and isinstance(before[0], SDFGState) and before[0] not in seen:
        state = before[0]
        seen.add(state)
        writes, value = copied_table_element(state, name, tables)
        if writes:
            return value
        before = region.predecessors(state)
    return None


def read_constant_table_guards(sdfg: SDFG) -> int:
    """Write each branch condition reading a scalar that the states on the one path into the branch copied from a 1-D
    integer constant at a literal index as that element. An unrolled species loop indexes with ``imelt[4]``, which folds to
    ``-99``, under ``if iphase[4] == 2``, read through a copy: with the guard read too (``0 == 2``) the dead copy falls
    away instead of indexing out of bounds.
    :return: the number of conditions rewritten."""
    rewritten = 0
    for region in sdfg.all_control_flow_regions(recursive=True):
        tables = OrderedSet(
            name
            for name, value in region.sdfg.constants.items()
            if np.ndim(value) == 1 and np.issubdtype(np.asarray(value).dtype, np.integer) and name in region.sdfg.arrays
        )
        if not tables:
            continue
        for block in region.nodes():
            if not isinstance(block, ConditionalBlock):
                continue
            for index, (condition, branch) in enumerate(block.branches):
                if condition is None:
                    continue
                code = ast.parse(condition.as_string, mode="eval")
                names = dict.fromkeys(
                    n.id for n in ast.walk(code) if isinstance(n, ast.Name) and n.id in region.sdfg.arrays
                )
                values = {name: guard_table_element(region, block, name, tables) for name in names}
                values = {name: value for name, value in values.items() if value is not None}
                if not values:
                    continue
                folded = ConnectorValues(values).visit(code)
                block.branches[index] = (properties.CodeBlock(ast.unparse(folded)), branch)
                rewritten += 1
    return rewritten


class ConnectorValues(ast.NodeTransformer):
    """Replace each name of ``values`` by its literal."""

    def __init__(self, values: dict[str, Any]) -> None:
        self.values = values

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id in self.values and isinstance(node.ctx, ast.Load):
            return ast.Constant(self.values[node.id])
        return node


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
        and sorted(index for index, _ in fill[1].values()) == list(range(int(sdfg.arrays[name].total_size)))
    }


def literal_write(state: SDFGState, edge, shape: tuple[int, ...]) -> tuple[int, object] | None:
    """``(flat row-major index, value)`` when ``edge`` comes from an input-less tasklet assigning a literal to one
    element of a table of ``shape``."""
    tasklet = edge.src
    if not isinstance(tasklet, nodes.Tasklet) or state.in_degree(tasklet) or state.out_degree(tasklet) != 1:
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
