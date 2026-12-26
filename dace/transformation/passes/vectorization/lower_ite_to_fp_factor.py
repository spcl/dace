# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Rewrite an integer-dtype ``ITE(c, t, e)`` call to ``c*t + (1-c)*e`` in place.

Exact: integers have no inf/nan, so the blend cannot leak a non-finite unselected
arm. Float/complex ``ITE`` keeps its real select instead.
"""

import ast
from typing import Any

import dace
from dace import properties
from dace.frontend.python.astutils import unparse
from dace.optionals import required
from dace.properties import CodeBlock
from dace.transformation import pass_pipeline as ppl


class _ITEToFpFactor(ast.NodeTransformer):
    # Replaces every ``ITE(c, t, e)`` call with ``cf*t + (1 - cf)*e`` where ``cf = <cast_dtype>(c)`` promotes the
    # (typically ``bool``) condition to the arm dtype, so the ``cf * t`` tile binop is uniform-dtype (the K-dim tile
    # path refuses a mixed ``bool * double`` binop).

    def __init__(self, cast_dtype: str | None = None) -> None:
        self.changed = False
        self._cast_dtype = cast_dtype

    def visit_Call(self, node: ast.Call) -> ast.AST:
        """Lower one ``ITE(c, t, e)`` call, recursing first."""
        # Recurse first so nested ``ITE(ITE(...), ...)`` lowers inside-out; the arms
        # are then rendered back to source with the shared ``astutils`` unparser.
        self.generic_visit(node)
        if not (isinstance(node.func, ast.Name) and node.func.id == "ITE" and len(node.args) == 3):
            return node
        # Integer-only blend (see module docstring); anything else keeps its ``ITE``.
        if self._cast_dtype is None or not self._cast_dtype.startswith(("int", "uint")):
            return node
        c, t, e = (unparse(arg) for arg in node.args)
        cf = f"dace.{self._cast_dtype}({c})" if self._cast_dtype is not None else f"({c})"
        replacement = ast.parse(f"{cf} * ({t}) + (1 - {cf}) * ({e})", mode="eval").body
        self.changed = True
        return ast.copy_location(replacement, node)


@properties.make_properties
class LowerITEToFpFactor(ppl.Pass):
    """Lower integer-dtype ``ITE`` calls to ``c*t + (1-c)*e`` (see module docstring)."""

    CATEGORY: str = "Vectorization Preparation"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Tasklets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def _ite_output_dtype(self, sdfg: dace.SDFG, state: dace.SDFGState, tasklet: dace.nodes.Tasklet) -> str | None:
        # The ``dace`` dtype name (e.g.
        out_edges = [e for e in state.out_edges(tasklet) if e.data is not None and e.data.data is not None]
        if not out_edges:
            return None
        dtype = required(sdfg.arrays[required(out_edges[0].data.data)]).dtype
        name = dtype.to_string()
        if name == "bool" or name not in vars(dace):
            return None
        return name

    def apply_pass(self, sdfg: dace.SDFG, _: dict[str, Any]) -> int | None:
        """Rewrite all ITE calls in Python tasklet bodies of ``sdfg``."""
        rewritten = 0
        for state in sdfg.states():
            for node in state.nodes():
                if not isinstance(node, dace.nodes.Tasklet):
                    continue
                code = node.code.as_string if isinstance(node.code, CodeBlock) else str(node.code)
                if "ITE(" not in code:
                    continue
                try:
                    tree = ast.parse(code, mode="exec")
                except SyntaxError:
                    # Non-Python tasklet body (e.g. raw CPP). The K1=fp_factor
                    # path only sees Python tasklets emitted by M3.1b/M3.2;
                    # leave anything else alone.
                    continue
                transformer = _ITEToFpFactor(self._ite_output_dtype(sdfg, state, node))
                new_tree = transformer.visit(tree)
                if not transformer.changed:
                    continue
                ast.fix_missing_locations(new_tree)
                node.code = CodeBlock(unparse(new_tree))
                rewritten += 1
        return rewritten or None
