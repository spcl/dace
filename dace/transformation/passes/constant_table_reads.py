# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Reads of constant lookup tables on interstate edges as the values they hold."""

import ast

import numpy as np
from ordered_set import OrderedSet

from dace import symbolic
from dace.sdfg import SDFG


def integer_tables(sdfg: SDFG) -> OrderedSet[str]:
    """The 1-D integer constants of ``sdfg``: the tables a read can replace by values."""
    return OrderedSet(
        name
        for name, value in sdfg.constants.items()
        if np.ndim(value) == 1 and np.issubdtype(np.asarray(value).dtype, np.integer)
    )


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
