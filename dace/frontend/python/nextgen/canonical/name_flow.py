# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Which names a piece of canonical Python code reads and writes.
"""

import ast
from collections.abc import Iterable
from typing import NamedTuple

from dace.frontend.python.nextgen.canonical import cpa


class NameFlow(NamedTuple):
    """The names of the surrounding scope that code reads and writes."""

    reads: set[str]
    bound: set[str]
    modified: set[str]  #: Names whose object is modified in place (``x[0] = 1``, ``x.y = 1``)

    @property
    def writes(self) -> set[str]:
        return self.bound | self.modified


def name_flow(code: ast.AST | Iterable[ast.AST]) -> NameFlow:
    """
    Computes the names that code reads and writes in the scope it is placed in.

    Names that are local to nested functions, lambda expressions, classes and comprehensions are not included. A name
    that is read after the code writes it counts as read. Modifying an object counts as reading its name as well.

    :param code: A syntax tree, or multiple.
    :return: The names read and written.
    """
    visitor = _NameFlowVisitor()
    visitor.visit_all([code] if isinstance(code, ast.AST) else code)
    return NameFlow(visitor.reads, visitor.bound, visitor.modified)


def tasklet_connections(tasklet: cpa.ExplicitTasklet | cpa.ExplicitConsume) -> NameFlow:
    """
    Computes the containers that the memlets of an explicit tasklet (``local << A[i]``, ``local >> B[i]``) name.

    :param tasklet: The tasklet, whose statements are not visible to syntax tree traversals.
    :return: The names read and written.
    """
    result = NameFlow(set(), set(), set())
    for statement in tasklet.statements:
        for node in ast.walk(statement):
            if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.LShift, ast.RShift)):
                name = _base_name(node.right)
                if name is not None:
                    (result.reads if isinstance(node.op, ast.LShift) else result.modified).add(name)
    return result


def _base_name(node: ast.AST) -> str | None:
    """The name at the start of a chain of attributes, subscripts and calls."""
    while isinstance(node, (ast.Attribute, ast.Subscript, ast.Call)):
        node = node.func if isinstance(node, ast.Call) else node.value
    return node.id if isinstance(node, ast.Name) else None


class _NameFlowVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.reads: set[str] = set()
        self.bound: set[str] = set()
        self.modified: set[str] = set()
        self.outer: set[str] = set()  #: Names declared as ``global`` or ``nonlocal``

    def visit_all(self, nodes: Iterable[ast.AST | None]) -> None:
        for node in nodes:
            if node is not None:
                self.visit(node)

    def _visit_scope(self, parameters: Iterable[str], nodes: Iterable[ast.AST], has_own_names: bool = True) -> None:
        """
        Visits code that has its own local names, and adds what it reads and writes outside of them.

        :param parameters: Names that the scope defines.
        :param nodes: The contents of the scope.
        :param has_own_names: If True, assignments in the scope define local names as well.
        """
        inner = _NameFlowVisitor()
        inner.visit_all(nodes)
        local = set(parameters)
        if has_own_names:
            local |= inner.bound - inner.outer
        self.reads |= inner.reads - local
        self.bound |= inner.bound - local
        self.modified |= inner.modified - local

    # Bindings

    def visit_Name(self, node: ast.Name) -> None:
        (self.reads if isinstance(node.ctx, ast.Load) else self.bound).add(node.id)

    def _visit_modification(self, node: ast.Attribute | ast.Subscript) -> None:
        if not isinstance(node.ctx, ast.Load):
            name = _base_name(node)
            if name is not None:
                self.modified.add(name)
        self.generic_visit(node)

    visit_Attribute = _visit_modification
    visit_Subscript = _visit_modification

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if isinstance(node.target, ast.Name):
            self.reads.add(node.target.id)
            self.modified.add(node.target.id)  # Arrays are updated in place
        self.generic_visit(node)

    def visit_alias(self, node: ast.alias) -> None:
        self.bound.add(node.asname or node.name.split(".")[0])

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        # The name of the exception is deleted at the end of the handler
        self._visit_scope([node.name], ast.iter_child_nodes(node), has_own_names=False)

    def _visit_named(self, node: ast.MatchAs | ast.MatchStar) -> None:
        if node.name is not None:
            self.bound.add(node.name)
        self.generic_visit(node)

    visit_MatchAs = _visit_named
    visit_MatchStar = _visit_named

    def visit_MatchMapping(self, node: ast.MatchMapping) -> None:
        if node.rest is not None:
            self.bound.add(node.rest)
        self.generic_visit(node)

    def _visit_declaration(self, node: ast.Global | ast.Nonlocal) -> None:
        self.outer.update(node.names)

    visit_Global = _visit_declaration
    visit_Nonlocal = _visit_declaration

    # Nested scopes

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda) -> None:
        arguments = node.args
        self.visit_all([*arguments.defaults, *arguments.kw_defaults])
        parameters = [*arguments.posonlyargs, *arguments.args, arguments.vararg, *arguments.kwonlyargs, arguments.kwarg]
        parameters = [parameter for parameter in parameters if parameter is not None]
        self.visit_all(parameter.annotation for parameter in parameters)
        if isinstance(node, ast.Lambda):
            body = [node.body]
        else:
            self.visit_all([*node.decorator_list, node.returns])
            self.bound.add(node.name)
            body = node.body
        self._visit_scope((parameter.arg for parameter in parameters), body)

    visit_FunctionDef = _visit_function
    visit_AsyncFunctionDef = _visit_function
    visit_Lambda = _visit_function

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.visit_all([*node.decorator_list, *node.bases, *node.keywords])
        self.bound.add(node.name)
        self._visit_scope((), node.body)

    def _visit_comprehension(self, node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp) -> None:
        targets = _NameFlowVisitor()
        targets.visit_all(generator.target for generator in node.generators)
        self._visit_scope(targets.bound, ast.iter_child_nodes(node), has_own_names=False)
        # The first iterable is evaluated outside of the scope
        self.visit(node.generators[0].iter)

    visit_ListComp = _visit_comprehension
    visit_SetComp = _visit_comprehension
    visit_DictComp = _visit_comprehension
    visit_GeneratorExp = _visit_comprehension

    # Canonical statements, whose contents are not visible to traversals

    def visit_OpaqueStmt(self, node: cpa.OpaqueStmt) -> None:
        self.reads |= node.inputs
        self.modified |= node.outputs

    def _visit_dataflow(self, node: cpa.ExplicitTasklet | cpa.ExplicitConsume) -> None:
        connections = tasklet_connections(node)
        self.reads |= connections.reads
        self.modified |= connections.modified
        local = {node.element, node.pe_index} if isinstance(node, cpa.ExplicitConsume) else set()
        # The code and the memlets (``local << A[i]``) can also use variables and symbols of the program
        for statement in node.statements:
            memlet = statement.value if isinstance(statement, ast.Expr) else None
            if isinstance(memlet, ast.BinOp) and isinstance(memlet.op, (ast.LShift, ast.RShift)):
                if isinstance(memlet.left, ast.Name):
                    local.add(memlet.left.id)
        inner = _NameFlowVisitor()
        inner.visit_all(node.statements)
        self.reads |= inner.reads - inner.bound - local - connections.modified

    visit_ExplicitTasklet = _visit_dataflow

    def visit_ExplicitConsume(self, node: cpa.ExplicitConsume) -> None:
        self.visit_all([node.stream])
        if node.scope_body:
            self._visit_scope((node.element, node.pe_index), node.statements)
        else:
            self._visit_dataflow(node)
