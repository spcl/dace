# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``RelaxIntegerPowers`` -- lower ``base ** exp`` to ``ipow`` where the exponent is a non-negative integer.

DaCe's symbolic C++ printer emits ``dace::math::pow`` (libm, ``double``) for a non-constant exponent, which is
illegal where an integer is required -- an array size, a subscript, or a loop bound.

``Pow(base, exp) -> ipow(base, exp)`` whenever ``exp`` is a provable non-negative integer: a non-negative integer
constant, an integer-valued float literal, or a symbolic integer proven ``>= 0`` under the facts at the expression:
the SDFG's facts and the enclosing iterator ranges (``K - i - 1`` with ``for i in range(K)``).
"""

import ast
import functools
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import sympy

from dace import SDFG, data, subsets, symbolic
from dace.frontend.python import astutils
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, SDFGState, SymbolResolver
from dace.symbolic import ipow
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation

#: The facts at the expression being relaxed, derived only when it holds a power.
FactsOf = Callable[[], symbolic.Facts]


def relaxed_exponent(exp: sympy.Expr, facts: symbolic.Facts) -> sympy.Expr | None:
    """The integer exponent to feed ``ipow``, or None to keep ``pow``."""
    if exp.is_Number:
        if exp.is_integer:
            value = int(exp)
        elif exp.is_real and float(exp) == int(float(exp)):
            value = int(float(exp))  # integer-valued float literal (2.0 -> 2)
        else:
            return None  # genuinely fractional (0.5 -> sqrt)
        return sympy.Integer(value) if value >= 0 else None  # negative: a reciprocal
    integer = symbolic.with_integers(exp, facts.integers).is_integer
    return exp if integer and symbolic.provably_nonnegative(exp, facts) else None


@dataclass(slots=True)
class PowerRelaxer:
    """One walk over an SDFG tree that rewrites every provable ``Pow`` in sizes, subscripts, bounds, conditions,
    interstate assignments and symbol mappings."""

    resolver: SymbolResolver
    relaxed: int = 0

    def relax(self, expr: Any, facts_of: FactsOf) -> Any:
        core = expr.expr if isinstance(expr, symbolic.SymExpr) else expr
        if not isinstance(core, sympy.Basic) or not core.has(sympy.Pow, *symbolic.ROUNDING_FUNCTIONS):
            return expr
        facts = facts_of()
        core = symbolic.with_c_divisions(core, facts)

        def to_ipow(base: sympy.Expr, exp: sympy.Expr) -> sympy.Expr:
            result = relaxed_exponent(exp, facts)
            if result is None:
                return base**exp
            self.relaxed += 1
            return ipow(base, result if not result.free_symbols else exp)

        relaxed = core.replace(sympy.Pow, to_ipow)
        # Drops a floor or ceiling around an integer ``ipow``
        return relaxed.replace(
            lambda node: (
                isinstance(node, (sympy.ceiling, sympy.floor))
                and node.args[0].has(ipow)
                and symbolic.with_integers(node.args[0], facts.integers).is_integer is True
            ),
            lambda node: node.args[0],
        )

    def relax_subset(self, sub: subsets.Subset, facts_of: FactsOf) -> None:
        if isinstance(sub, subsets.Range):
            sub.ranges = [tuple(self.relax(component, facts_of) for component in rng) for rng in sub.ranges]

    def relax_descriptor(self, desc: data.Array, facts_of: FactsOf) -> None:
        desc.shape = tuple(self.relax(item, facts_of) for item in desc.shape)
        desc.strides = tuple(self.relax(item, facts_of) for item in desc.strides)
        desc.offset = tuple(self.relax(item, facts_of) for item in desc.offset)
        desc.total_size = self.relax(desc.total_size, facts_of)

    def relax_text(self, text: str, facts_of: FactsOf) -> str | None:
        """The Python expression with each provable ``**`` rewritten to ``ipow`` and ``//`` to ``int_floor``, or None if
        none was.

        Rewrites the ``**`` nodes of the AST in place: a round trip through SymPy would reorder the floating-point
        arithmetic around them and print array accesses as ``Subscript(...)`` calls.
        """
        if not text or not any(operation in text for operation in ("**", "//", "py_floor")):
            return None
        try:
            tree = ast.parse(text)
        except SyntaxError:
            return None
        relaxer = self

        class PowToIpow(ast.NodeTransformer):
            def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
                self.generic_visit(node)
                if isinstance(node.op, ast.FloorDiv):
                    call = ast.Call(ast.Name("py_floor", ast.Load()), [node.left, node.right], [])
                    lowered = self.visit_Call(ast.copy_location(call, node))
                    return node if astutils.rname(lowered) == "py_floor" else lowered
                if not isinstance(node.op, ast.Pow):
                    return node
                try:
                    exp = symbolic.pystr_to_symbolic(ast.unparse(node.right))
                except (sympy.SympifyError, SyntaxError, TypeError):  # a non-symbolic exponent stays a power
                    return node
                result = relaxed_exponent(exp, facts_of()) if isinstance(exp, sympy.Expr) else None
                if result is None:
                    return node
                relaxer.relaxed += 1
                power = node.right if result.free_symbols else ast.Constant(int(result))
                return ast.copy_location(ast.Call(ast.Name("ipow", ast.Load()), [node.left, power], []), node)

            def visit_Call(self, node: ast.Call) -> ast.AST:
                self.generic_visit(node)
                if astutils.rname(node) != "py_floor":
                    return node
                quotient = symbolic.with_c_divisions(symbolic.pystr_to_symbolic(ast.unparse(node)), facts_of())
                if isinstance(quotient, symbolic.int_floor):
                    relaxer.relaxed += 1
                    node.func = ast.copy_location(ast.Name("int_floor", ast.Load()), node.func)
                return node

        before = self.relaxed
        tree = PowToIpow().visit(tree)
        return ast.unparse(tree) if self.relaxed > before else None

    def relax_code(self, code: CodeBlock | None, facts_of: FactsOf) -> None:
        # Loop bounds and conditions codegen through the interstate-edge unparser, where an unrelaxed ``R**e``
        # becomes a ``double`` bound that can round to an extra iteration.
        if code is None:
            return
        relaxed = self.relax_text(code.as_string, facts_of)
        if relaxed is not None:
            code.as_string = relaxed

    def relax_assignments(self, assignments: dict[str, str], facts_of: FactsOf) -> None:
        for var, value in list(assignments.items()):
            if isinstance(value, str):
                relaxed = self.relax_text(value, facts_of)
                if relaxed is not None:
                    assignments[var] = relaxed

    def relax_symbol_mapping(self, nsdfg: nodes.NestedSDFG, facts_of: FactsOf) -> None:
        for name, value in list(nsdfg.symbol_mapping.items()):
            core = value.expr if isinstance(value, symbolic.SymExpr) else value
            if not isinstance(core, sympy.Basic):
                continue
            relaxed = self.relax(core, facts_of)
            if relaxed is not core:
                nsdfg.symbol_mapping[name] = relaxed

    def visit_sdfg(self, sdfg: SDFG) -> None:
        relaxed_arrays: set[str] = set()
        self.visit_region(sdfg, relaxed_arrays)
        # A nested SDFG's argument may have no access node of its own; left as ``R**e`` it would no longer match
        # the parent's relaxed descriptor, which validation compares it with.
        for name, desc in sdfg.arrays.items():
            if name not in relaxed_arrays and isinstance(desc, data.Array):
                self.relax_descriptor(desc, lambda: self.resolver.facts_at(sdfg))

    def visit_region(self, region: ControlFlowRegion, relaxed_arrays: set[str]) -> None:

        def inside() -> symbolic.Facts:
            return self.resolver.facts_at(region)

        for iedge in region.edges():
            if iedge.data is None:
                continue
            self.relax_assignments(iedge.data.assignments, inside)
            self.relax_code(iedge.data.condition, inside)
        for block in region.nodes():
            if isinstance(block, LoopRegion):
                # The condition and the init see the iterator outside its body range (the condition fails at
                # ``i = end + step``; init runs before binding it), so they are relaxed under the enclosing facts.
                self.relax_code(block.loop_condition, inside)
                self.relax_code(block.init_statement, inside)
                self.relax_code(block.update_statement, functools.partial(self.resolver.facts_at, block))
                self.visit_region(block, relaxed_arrays)
            elif isinstance(block, SDFGState):
                self.visit_state(block, relaxed_arrays)
            elif isinstance(block, ConditionalBlock):
                for condition, branch in block.branches:
                    self.relax_code(condition, inside)
                    self.visit_region(branch, relaxed_arrays)
            elif isinstance(block, ControlFlowRegion):
                self.visit_region(block, relaxed_arrays)

    def visit_state(self, state: SDFGState, relaxed_arrays: set[str]) -> None:
        sdfg = state.sdfg
        children = state.scope_children()

        def at(node: nodes.Node) -> FactsOf:
            return lambda: self.resolver.facts_at(state, node)

        def descend(entry: nodes.EntryNode | None) -> None:
            for node in children[entry]:
                if isinstance(node, nodes.MapEntry):
                    self.relax_subset(node.map.range, at(node))
                    descend(node)
                elif isinstance(node, nodes.NestedSDFG):
                    self.relax_symbol_mapping(node, at(node))
                    self.visit_sdfg(node.sdfg)
                elif isinstance(node, nodes.AccessNode) and node.data not in relaxed_arrays:
                    relaxed_arrays.add(node.data)
                    desc = sdfg.arrays.get(node.data)
                    if isinstance(desc, data.Array):
                        self.relax_descriptor(desc, at(node))

        descend(None)
        for edge in state.edges():
            if edge.data is None:
                continue
            for sub in (edge.data.subset, edge.data.other_subset):
                if sub is not None:
                    self.relax_subset(sub, at(edge.dst))


@transformation.explicit_cf_compatible
class RelaxIntegerPowers(ppl.Pass):
    """Prepares size, subscript and bound expressions for code generation. Lowers a power with a nonnegative integer
    exponent to ``ipow``, and Python's division and modulo to C's where both round alike."""

    CATEGORY: str = "Simplification"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Descriptors | ppl.Modifies.Memlets | ppl.Modifies.Nodes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> set:
        return set()

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:return: The number of powers relaxed, or None if none was."""
        relaxer = PowerRelaxer(SymbolResolver())
        relaxer.visit_sdfg(sdfg)
        return relaxer.relaxed or None
