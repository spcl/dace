# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Replaces reads of views in control flow code with reads of the containers they view."""

import ast

from dace import symbolic
from dace.frontend.python import astutils
from dace.properties import CodeBlock
from dace.sdfg.analysis.schedule_tree import treenodes as tn


def _symbolic_to_ast(expression: symbolic.SymbolicType) -> ast.expr:
    return ast.parse(symbolic.symstr(expression), mode="eval").body


class _ViewInliner(ast.NodeTransformer):
    """
    Replaces elements of views by the elements of the containers they view.

    :param views: The views that are defined where the code is evaluated, by name.
    """

    def __init__(self, views: dict[str, tn.ViewNode]) -> None:
        self.views = views
        self.replaced = False

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        node = self.generic_visit(node)
        if not isinstance(node.value, ast.Name) or node.value.id not in self.views:
            return node
        view = self.views[node.value.id]
        subset = view.memlet.subset
        view_shape, sizes = tuple(view.view_desc.shape), tuple(subset.size())
        dimensions = list(range(len(sizes)))
        if view_shape != sizes:
            dimensions = [i for i, size in enumerate(sizes) if size != 1]
        indices = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        if (
            view_shape != tuple(sizes[i] for i in dimensions)
            or len(indices) != len(dimensions)
            or any(isinstance(index, ast.Slice) for index in indices)
            or view.view_desc.dtype != view.src_desc.dtype
        ):
            raise NotImplementedError(
                f'Control flow reads "{astutils.unparse(node)}", a view that is not a slice of "{view.source}"'
            )

        source_indices = [_symbolic_to_ast(begin) for begin in subset.min_element()]
        for dimension, index in zip(dimensions, indices):
            _, _, step = subset.ndrange()[dimension]
            offset = ast.BinOp(left=index, op=ast.Mult(), right=_symbolic_to_ast(step)) if step != 1 else index
            source_indices[dimension] = ast.BinOp(left=source_indices[dimension], op=ast.Add(), right=offset)
        self.replaced = True
        element = ast.Subscript(
            value=ast.Name(id=view.source, ctx=ast.Load()),
            slice=ast.Tuple(elts=source_indices, ctx=ast.Load()),
            ctx=node.ctx,
        )
        return self.visit(element)  # The source may be a view itself


def _inline(code: CodeBlock, views: dict[str, tn.ViewNode]) -> bool:
    """Inlines views in a code block in-place. Returns whether the code changed."""
    if not isinstance(code.code, list) or not views:
        return False
    inliner = _ViewInliner(views)
    statements = [inliner.visit(astutils.copy_tree(statement)) for statement in code.code]
    if inliner.replaced:
        code.code = [ast.fix_missing_locations(statement) for statement in statements]
    return inliner.replaced


def inline_views_in_control_flow(stree: tn.ScheduleTreeRoot) -> None:
    """
    Replaces views in conditions, loop headers, and symbol assignments by the containers they view, in-place.

    Views are bound by the dataflow of a state, so that code which is evaluated between states cannot read them.

    :param stree: The schedule tree to modify.
    """
    views: dict[str, tn.ViewNode] = {}
    for node in stree.preorder_traversal():
        if isinstance(node, tn.ViewNode):
            views[node.target] = node
        elif isinstance(node, (tn.ControlFlowScope, tn.AssignNode)):
            changed = [_inline(code, views) for code in node.own_code_blocks]
            if any(changed) and isinstance(node, tn.AssignNode) and node.edge is not None:
                node.edge.assignments[node.name] = node.value.as_string
