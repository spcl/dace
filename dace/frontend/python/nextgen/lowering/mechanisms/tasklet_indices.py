# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Converts negative indices in the code of explicit tasklets.

A connector of an explicit tasklet can refer to several elements (``v << A[2:8]``), which the code of the tasklet
accesses by their position (``v[k]``). Negative positions count from the end of the memlet, as in Python.
"""

import ast

import numpy
import sympy

from dace import data, symbolic
from dace.frontend.python import astutils
from dace.frontend.python.nextgen.lowering.access import wrap_index_code
from dace.frontend.python.nextgen.lowering.registry import LoweringState
from dace.frontend.python.nextgen.semantics.indexing import index_slots
from dace.memlet import Memlet


def wrap_tasklet_indices(
    statements: list[ast.stmt], memlets: dict[str, Memlet], state: LoweringState
) -> list[ast.stmt]:
    """
    Converts the negative indices of connectors in tasklet code.

    :param statements: The Python code of the tasklet.
    :param memlets: The memlet of each connector.
    :param state: The lowering state.
    :return: The new code.
    """
    if not any(isinstance(node, ast.Subscript) for statement in statements for node in ast.walk(statement)):
        return statements
    converter = _IndexConverter(statements, memlets, state)
    return [ast.fix_missing_locations(converter.visit(astutils.copy_tree(statement))) for statement in statements]


class _IndexConverter(ast.NodeTransformer):
    def __init__(self, statements: list[ast.stmt], memlets: dict[str, Memlet], state: LoweringState):
        self.memlets = memlets
        self.state = state
        nodes = [node for statement in statements for node in ast.walk(statement)]
        self.assigned = [node.id for node in nodes if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)]
        #: The first and last value of the loop variables around the current expression
        self.ranges: dict[str, tuple[sympy.Expr, sympy.Expr]] = {}

    def visit_For(self, node: ast.For) -> ast.For:
        node.iter = self.visit(node.iter)
        bounds = self._loop_range(node)
        previous = self.ranges
        if bounds is not None:
            self.ranges = {**previous, node.target.id: bounds}
        node.body = [self.visit(statement) for statement in node.body]
        self.ranges = previous
        node.orelse = [self.visit(statement) for statement in node.orelse]
        return node

    def visit_Subscript(self, node: ast.Subscript) -> ast.Subscript:
        self.generic_visit(node)
        memlet = self.memlets.get(node.value.id) if isinstance(node.value, ast.Name) else None
        if memlet is None or not isinstance(self.state.context.containers[memlet.data], data.Array):
            return node
        # Connectors do not have the dimensions in which the memlet has one element
        extents = [size for size in memlet.subset.size() if size != 1]
        indices = index_slots(node.slice)
        if len(indices) != len(extents) or any(isinstance(index, ast.Slice) for index in indices):
            return node
        converted = [
            wrap_index_code(index, extent, self._is_nonnegative(index, extent))
            for index, extent in zip(indices, extents)
        ]
        node.slice = ast.Tuple(elts=converted, ctx=ast.Load()) if isinstance(node.slice, ast.Tuple) else converted[0]
        return node

    def _is_nonnegative(self, index: ast.expr, extent: symbolic.SymbolicType) -> bool | None:
        """The sign of an index (see :meth:`.ProgramContext.is_nonnegative`), or None if it is not known."""
        if isinstance(index, ast.Name) and index.id in self.memlets:
            dtype = self.state.context.containers[self.memlets[index.id].data].dtype
            return True if numpy.issubdtype(dtype.as_numpy_dtype(), numpy.unsignedinteger) else None
        expression = self._symbolic(index)
        if expression is None:
            return None
        context = self.state.context
        previous = context.active_symbols
        context.active_symbols = {**previous, **{_loop_symbol(name): each for name, each in self.ranges.items()}}
        try:
            return context.is_nonnegative(expression, extent)
        finally:
            context.active_symbols = previous

    def _loop_range(self, loop: ast.For) -> tuple[sympy.Expr, sympy.Expr] | None:
        """The bounds of ``for i in range(...)`` with a positive step, if the body does not assign ``i``."""
        call = loop.iter
        if not isinstance(loop.target, ast.Name) or self.assigned.count(loop.target.id) != 1:
            return None
        if not isinstance(call, ast.Call) or astutils.rname(call.func) != "range":
            return None
        arguments = [self._symbolic(argument) for argument in call.args]
        if not arguments or None in arguments or (len(arguments) == 3 and not arguments[2].is_positive):
            return None
        first, stop = (sympy.Integer(0), arguments[0]) if len(arguments) == 1 else arguments[:2]
        return first, stop - 1

    def _symbolic(self, expression: ast.expr) -> sympy.Expr | None:
        """Converts an expression, or returns None if it uses names that are only known in the tasklet."""
        names = {node.id for node in ast.walk(expression) if isinstance(node, ast.Name)}
        if names & (self.memlets.keys() | set(self.assigned) - self.ranges.keys()):
            return None
        replacements = {name: _loop_symbol(name) for name in names & self.ranges.keys()}
        renamed = astutils.ASTFindReplace(replacements).visit(astutils.copy_tree(expression))
        try:
            return symbolic.pystr_to_symbolic(astutils.unparse(renamed))
        except Exception:  # Not symbolic, for example because it calls a function
            return None


def _loop_symbol(name: str) -> str:
    """The name of a loop variable during the analysis, as the program can have a variable with the same name."""
    return f"__tasklet_{name}"
