# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Vectorization prep passes rewriting Python tasklet bodies: power expansion,
math-prefix stripping, modulo renaming."""

import ast
import math
from collections.abc import Callable
from typing import Any

import sympy

import dace
from dace import SDFG, properties, symbolic, transformation
from dace.codegen import cppunparse
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.transformation import pass_pipeline as ppl
from dace.transformation.helpers import CodeBlock


def _rewrite_python_tasklet_bodies(sdfg: SDFG, rewrite: Callable[[str], str]) -> int:
    rewritten = 0
    for node, _ in sdfg.all_nodes_recursive():
        if not isinstance(node, dace.sdfg.nodes.Tasklet):
            continue
        if node.code.language != dace.dtypes.Language.Python:
            continue
        ast_str = node.code.as_string
        new_ast_str = rewrite(ast_str)
        if new_ast_str != ast_str:
            node.code = CodeBlock(new_ast_str, language=dace.Language.Python)
            # Re-read via CodeBlock: unparser round-trip can undo a spelling-only change; counting
            # intent instead of result would stop a fixpoint pipeline from converging.
            if node.code.as_string != ast_str:
                rewritten += 1
    return rewritten


class PowerOperatorExpander(ast.NodeTransformer):
    """Expands ``**`` and ``pow``/``math.pow`` calls of a literal exponent into what the scalar code generator writes:
    a product for an integer, a square root for ``0.5`` and its reciprocal for ``-0.5``."""

    @staticmethod
    def _is_pow_call(call_node: ast.Call) -> bool:
        # True for two-arg pow(x, y) / math.pow(x, y).
        if len(call_node.args) != 2:
            return False
        func = call_node.func
        if isinstance(func, ast.Name) and func.id == "pow":
            return True
        if (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id == "math"
            and func.attr == "pow"
        ):
            return True
        return False

    def _expand_pow(self, left: ast.AST, right: ast.AST, loc: ast.AST) -> ast.AST:
        # A square root is exact and costs a fraction of ``pow``: a vectorized lane computes what a scalar one does.
        power = cppunparse.numeric_power_value(right)
        if power is not None and float(power) in (0.5, -0.5):
            root = ast.Call(func=ast.Name(id="sqrt", ctx=ast.Load()), args=[left], keywords=[])
            if power < 0:
                root = ast.BinOp(left=ast.Constant(value=1.0), op=ast.Div(), right=root)
            return ast.fix_missing_locations(ast.copy_location(root, loc))
        # Integer-like exponent -> unrolled multiplication.
        if isinstance(right, ast.Constant):
            val = right.value
            if isinstance(val, int):
                n = val
            elif isinstance(val, float) and val.is_integer():
                n = int(val)
            else:
                n = None

            if n is not None:
                if n > 1:
                    new_node = ast.copy_location(left, left)
                    for _ in range(n - 1):
                        new_node = ast.BinOp(
                            left=ast.copy_location(new_node, left),
                            op=ast.Mult(),
                            right=ast.copy_location(ast.fix_missing_locations(left), left),
                        )
                    return ast.copy_location(new_node, loc)
                # n in {0, 1}: keep as BinOp Pow, caller decides.
                return ast.copy_location(ast.BinOp(left=left, op=ast.Pow(), right=right), loc)

        # Non-constant/non-integer exponent: keep as BinOp Pow for the tile binop to classify
        # (integer -> ipow, else std::pow). exp(right*log(left)) is NaN for a negative base;
        # sin(x)**2 hit this since a ufunc-form exponent arrives as a connector, not a literal.
        return ast.copy_location(ast.BinOp(left=left, op=ast.Pow(), right=right), loc)

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        """Expand a ``**`` binary operation."""
        self.generic_visit(node)
        if isinstance(node.op, ast.Pow):
            return self._expand_pow(node.left, node.right, node)
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        """Expand a ``pow``/``math.pow`` call."""
        self.generic_visit(node)
        if self._is_pow_call(node):
            return self._expand_pow(node.args[0], node.args[1], node)
        return node


#: math-module numeric constants (attribute access, not a call, so the prefix-strip below can't
#: reach them). Emitted as fp64 literals: matches numpy's float64 promotion for math.pi et al.
_MATH_CONSTANTS: dict[str, float] = {"pi": math.pi, "e": math.e, "tau": math.tau}


class RemoveMathPrefix(ast.NodeTransformer):
    """Rewrites ``math.xxx(...)`` calls to ``xxx(...)`` (stripping the prefix) and ``math.pi`` /
    ``math.e`` / ``math.tau`` numeric constants to their fp64 literals."""

    def visit_Attribute(self, node: ast.Attribute) -> ast.expr:
        """Replace a ``math.<const>`` numeric constant with its fp64 literal.

        :param node: the attribute node.
        :returns: an :class:`ast.Constant` for a known math constant, else the node.
        """
        self.generic_visit(node)
        if isinstance(node.value, ast.Name) and node.value.id == "math" and node.attr in _MATH_CONSTANTS:
            return ast.copy_location(ast.Constant(value=_MATH_CONSTANTS[node.attr]), node)
        return node

    def visit_Call(self, node: ast.Call) -> ast.expr:
        """Strip the ``math.`` prefix from a call.

        :param node: the call node.
        :returns: the (possibly de-prefixed) call node.
        """
        self.generic_visit(node)
        if isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name) and node.func.value.id == "math":
                node.func = ast.Name(id=node.func.attr, ctx=ast.Load())

        return node


def expand_pow(src: str) -> str:
    # Expand power operators/calls in Python source.
    tree = ast.parse(src)
    tree = PowerOperatorExpander().visit(tree)
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)


def _remove_math_prefix_from_source(source: str) -> str:
    # Rewrite ``math.xxx`` to ``xxx`` in Python source.
    tree = ast.parse(source)
    tree = RemoveMathPrefix().visit(tree)
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)


#: Floored modulo spellings, renamed to ``py_mod``; C's, renamed to ``c_mod``. A bare ``%`` in an SDFG is C's too.
FLOORED_MODULO_NAMES = frozenset({"Mod", "PyMod", "FtnModulo", "ftn_modulo"})
C_MODULO_NAMES = frozenset({"CMod", "FtnMod", "ftn_mod"})


class ModuloToPyModExpander(ast.NodeTransformer):
    """Rename every modulo to a call of the runtime function: ``PyMod(a, b)`` and ``FtnModulo(a, b)`` to
    ``py_mod(a, b)``, ``a % b``, ``CMod(a, b)`` and ``FtnMod(a, b)`` to ``c_mod(a, b)``."""

    def __init__(self) -> None:
        super().__init__()
        self.renamed = False

    @staticmethod
    def call(name: str, args: list[ast.expr], like: ast.AST) -> ast.Call:
        return ast.copy_location(ast.Call(func=ast.Name(id=name, ctx=ast.Load()), args=args, keywords=[]), like)

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id in FLOORED_MODULO_NAMES | C_MODULO_NAMES:
            node.func = ast.copy_location(
                ast.Name(id="py_mod" if node.func.id in FLOORED_MODULO_NAMES else "c_mod", ctx=ast.Load()), node.func
            )
            self.renamed = True
        return node

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        if not isinstance(node.op, ast.Mod) or (
            isinstance(node.left, ast.Constant) and isinstance(node.left.value, str)
        ):
            return node
        self.renamed = True
        return self.call("c_mod", [node.left, node.right], node)

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.AST:
        self.generic_visit(node)
        if not isinstance(node.op, ast.Mod):
            return node
        self.renamed = True
        current = ast.copy_location(ast.parse(ast.unparse(node.target), mode="eval").body, node.target)
        return ast.copy_location(
            ast.Assign(targets=[node.target], value=self.call("c_mod", [current, node.value], node)), node
        )


def _rewrite_modulo(src: str) -> str:
    # Rename modulos to ``py_mod`` and ``c_mod`` in a Python source string; ``src`` itself when none.
    if "%" not in src and not any(name in src for name in FLOORED_MODULO_NAMES | C_MODULO_NAMES):
        return src
    expander = ModuloToPyModExpander()
    tree = expander.visit(ast.parse(src))
    if not expander.renamed:
        return src
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)


_PY_MOD = symbolic.py_mod


def _subs_py_mod_symbolic(expr: symbolic.SymbolicType) -> symbolic.SymbolicType:
    # Rewrite every floored sympy ``Mod(a, b)`` in ``expr`` to ``py_mod(a, b)``; ``CMod`` stays, which the access
    # classifier gathers.
    if not isinstance(expr, sympy.Basic) or not expr.has(sympy.Mod):
        return expr
    return expr.replace(sympy.Mod, _PY_MOD)


def _subset_has_mod(subset: dace.subsets.Subset | None) -> bool:
    # Whether any component expression of ``subset`` contains a sympy ``Mod``.
    if isinstance(subset, dace.subsets.Range):
        exprs = [x for rng in subset.ranges for x in rng]
    else:
        return False
    return any(isinstance(x, sympy.Basic) and x.has(sympy.Mod) for x in exprs)


def _rewrite_subset_modulo(subset: dace.subsets.Subset) -> dace.subsets.Subset:
    # Return a copy of ``subset`` with every ``Mod`` rewritten to ``py_mod``.
    if isinstance(subset, dace.subsets.Range):
        return dace.subsets.Range(
            [
                (_subs_py_mod_symbolic(b), _subs_py_mod_symbolic(e), _subs_py_mod_symbolic(s))
                for b, e, s in subset.ranges
            ]
        )
    return subset


class _BodyRewritePass(ppl.Pass):
    # Base for vectorization preprocessing passes that rewrite Python tasklet bodies in place.
    CATEGORY: str = "Optimization Preparation"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Tasklets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def _rewrite(self, src: str) -> str:
        raise NotImplementedError

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Apply the subclass rewrite to all Python tasklet bodies.

        :param sdfg: the SDFG rewritten in place.
        :param pipeline_results: unused pipeline results.
        :returns: how many tasklet bodies changed, or None if none did.
        """
        rewritten = _rewrite_python_tasklet_bodies(sdfg, self._rewrite)
        return rewritten or None


@properties.make_properties
@transformation.explicit_cf_compatible
class PowerOperatorExpansion(_BodyRewritePass):
    """Pass that expands power operators/calls in every Python tasklet body."""

    def _rewrite(self, src: str) -> str:
        return expand_pow(src)


@properties.make_properties
@transformation.explicit_cf_compatible
class RewriteModuloToPyMod(_BodyRewritePass):
    """Spell every modulo in an SDFG as the runtime call, ``py_mod`` for a floored one and ``c_mod`` for C's (``%``):
    tasklets, loop and branch conditions, subsets, map ranges and interstate edges."""

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Tasklets | ppl.Modifies.Memlets | ppl.Modifies.InterstateEdges | ppl.Modifies.Scopes

    def _rewrite(self, src: str) -> str:
        # Retained so the pass still composes as a plain body rewrite if reused.
        return _rewrite_modulo(src)

    @staticmethod
    def _rewritten_codeblock(cb: CodeBlock | None) -> CodeBlock | None:
        # Return a CodeBlock with floored modulo calls renamed to ``py_mod``; the original if unchanged.
        if cb is None or cb.language != dace.dtypes.Language.Python:
            return cb
        src = cb.as_string
        if not src:
            return cb
        new = _rewrite_modulo(src)
        return CodeBlock(new, language=dace.Language.Python) if new != src else cb

    def _rewrite_control_flow(self, g: SDFG) -> int:
        # Rename floored modulo calls in loop-bound codeblocks and branch conditions of ``g``.
        rewritten = 0
        for cfg in g.all_control_flow_regions(recursive=True):
            if isinstance(cfg, LoopRegion):
                new = self._rewritten_codeblock(cfg.loop_condition)
                if new is not cfg.loop_condition:
                    cfg.loop_condition = new
                    rewritten += 1
                new = self._rewritten_codeblock(cfg.init_statement)
                if new is not cfg.init_statement:
                    cfg.init_statement = new
                    rewritten += 1
                new = self._rewritten_codeblock(cfg.update_statement)
                if new is not cfg.update_statement:
                    cfg.update_statement = new
                    rewritten += 1
            elif isinstance(cfg, ConditionalBlock):
                for index, (condition, body) in enumerate(cfg.branches):
                    new = self._rewritten_codeblock(condition)
                    if new is not condition:
                        cfg.branches[index] = (new, body)
                        rewritten += 1
        return rewritten

    def _rewrite_interstate_edges(self, g: SDFG) -> int:
        # Rename floored modulo calls in interstate-edge conditions and assignment RHS of ``g``.
        rewritten = 0
        for e in g.all_interstate_edges(recursive=True):
            ise = e.data
            new_cond = self._rewritten_codeblock(ise.condition)
            if new_cond is not ise.condition:
                ise.condition = new_cond
                rewritten += 1
            for var, rhs in list(ise.assignments.items()):
                new_rhs = _rewrite_modulo(rhs)
                if new_rhs != rhs:
                    ise.assignments[var] = new_rhs
                    rewritten += 1
        return rewritten

    def _rewrite_memlets_and_ranges(self, g: SDFG) -> int:
        # Rewrite symbolic ``Mod`` in memlet subsets and map ranges of ``g``.
        rewritten = 0
        for state in g.states():
            for e in state.edges():
                m = e.data
                if m is None:
                    continue
                if m.subset is not None and _subset_has_mod(m.subset):
                    m.subset = _rewrite_subset_modulo(m.subset)
                    rewritten += 1
                if m.other_subset is not None and _subset_has_mod(m.other_subset):
                    m.other_subset = _rewrite_subset_modulo(m.other_subset)
                    rewritten += 1
            for node in state.nodes():
                if isinstance(node, dace.nodes.MapEntry) and _subset_has_mod(node.map.range):
                    node.map.range = _rewrite_subset_modulo(node.map.range)
                    rewritten += 1
        return rewritten

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Spell every floored modulo of ``sdfg`` as ``py_mod``.

        :param sdfg: the SDFG rewritten in place.
        :param pipeline_results: unused pipeline results.
        :returns: how many sites were rewritten, or None if none were.
        """
        rewritten = _rewrite_python_tasklet_bodies(sdfg, _rewrite_modulo)
        # Remaining sites are per-SDFG (state/CFG/edge walks don't descend into nested SDFGs).
        for g in sdfg.all_sdfgs_recursive():
            rewritten += self._rewrite_control_flow(g)
            rewritten += self._rewrite_interstate_edges(g)
            rewritten += self._rewrite_memlets_and_ranges(g)
        return rewritten or None


@properties.make_properties
@transformation.explicit_cf_compatible
class RemoveMathCall(ppl.Pass):
    """Pass that strips the ``math.`` prefix from the RHS of assignment tasklets."""

    CATEGORY: str = "Optimization Preparation"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Tasklets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Strip ``math.`` from the RHS of every Python assignment tasklet.

        :param sdfg: the SDFG rewritten in place.
        :param pipeline_results: unused pipeline results.
        :returns: how many tasklet bodies changed, or None if none did.
        """
        # Open-coded: splits on " = " and rewrites only the RHS, which the body-rewrite helper
        # doesn't support.
        rewritten = 0
        for node, _ in sdfg.all_nodes_recursive():
            if not isinstance(node, dace.sdfg.nodes.Tasklet):
                continue
            if node.code.language != dace.dtypes.Language.Python:
                continue
            ast_str = node.code.as_string
            if len(ast_str.split(" = ")) != 2:
                continue
            ast_left, ast_right = ast_str.split(" = ")
            ast_left = ast_left.strip()
            ast_right = ast_right.strip()
            new_ast_right = _remove_math_prefix_from_source(ast_right)
            if new_ast_right != ast_right:
                node.code = CodeBlock(ast_left + " = " + new_ast_right, language=dace.Language.Python)
                # Count what CodeBlock kept, not what was intended (see the round-trip note above).
                if node.code.as_string != ast_str:
                    rewritten += 1
            assert "math." not in new_ast_right
            assert "math." not in node.code.as_string
        return rewritten or None
