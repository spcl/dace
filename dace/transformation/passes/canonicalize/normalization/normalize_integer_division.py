# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""One integer-division spelling: ``py_floor`` in symbolic code, truncation in the assignments of interstate edges, and
true division in conditions."""

import ast
from typing import Any

import sympy

from dace import SDFG, dtypes, symbolic
from dace import data as dt
from dace.frontend.python import astutils
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.sdfg.type_inference import condition_types, has_division, true_integer_divisions
from dace.subsets import Range, Subset
from dace.symbolic import as_expr
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.scalar_to_symbol import truncate_integer_divisions


def normalize(expr: symbolic.SymbolicType) -> symbolic.SymbolicType:
    """``expr`` with every ``sympy.floor`` replaced by the equivalent ``py_floor``."""
    if not isinstance(expr, sympy.Basic):
        return expr
    floors = expr.atoms(sympy.floor)
    if not floors:
        return expr
    replacements = {}
    for node in floors:
        numerator, denominator = as_expr(sympy.together(node.args[0])).as_numer_denom()
        # py_floor(a, b) equals floor(a / b) only for integer a and b, and py_floor(a, 1) folds to a: keep the
        # floor of sqrt(N), 0.5*N or log(N), whose quotient is not one of two integers.
        if denominator == 1 or not (integral(numerator) and integral(denominator)):
            continue
        replacements[node] = symbolic.py_floor(numerator, denominator)
    return expr.subs(replacements)


def integral(expr: sympy.Expr) -> bool:
    """Whether ``expr`` is an integer once its symbols are, as index and shape symbols are."""
    ints = {sym: sympy.Dummy(sym.name, integer=True) for sym in expr.free_symbols}
    return expr.xreplace(ints).is_integer is True


def normalize_subset(subset: Subset | None) -> bool:
    """Normalize a subset in place; returns whether anything changed."""
    changed = False
    if isinstance(subset, Range):
        for i, dim in enumerate(subset.ranges):
            rewritten = tuple(normalize(bound) for bound in dim)
            if rewritten != tuple(dim):
                subset.ranges[i] = rewritten
                changed = True
    return changed


def normalize_descriptor(desc: dt.Data) -> int:
    """Normalize a descriptor's shape (and an array's strides/offset). Returns the rewrite count."""
    count = 0
    reshaped = tuple(normalize(dim) for dim in desc.shape)
    if reshaped != tuple(desc.shape):
        desc.shape = reshaped
        count += 1
    if isinstance(desc, dt.Array):
        rewritten_strides = [normalize(v) for v in desc.strides]
        if rewritten_strides != list(desc.strides):
            desc.strides = rewritten_strides
            count += 1
        rewritten_offset = [normalize(v) for v in desc.offset]
        if rewritten_offset != list(desc.offset):
            desc.offset = rewritten_offset
            count += 1
        rewritten_total = normalize(desc.total_size)
        if rewritten_total != desc.total_size:
            desc.total_size = rewritten_total
            count += 1
    return count


def truncate_edge_divisions(sdfg: SDFG) -> int:
    """Respell the integer ``/`` of every interstate assignment in ``sdfg`` (not nested SDFGs). Returns the count."""
    count = 0
    types = {**sdfg.symbols, **{name: desc.dtype for name, desc in sdfg.arrays.items()}}
    for edge in sdfg.all_interstate_edges():
        for name, value in edge.data.assignments.items():
            if "/" not in value:
                continue
            rewritten = truncate_integer_divisions(value, types)
            # Against the unparsed original: unparsing alone may respell the text
            if rewritten != astutils.unparse(ast.parse(value, mode="eval").body):
                edge.data.assignments[name] = rewritten
                count += 1
    return count


def divide_exactly(condition: CodeBlock | None, types: dict[str, dtypes.typeclass]) -> int:
    """Respell the ``/`` between integers in ``condition``, which Python and SymPy take as a true division, so that no
    pass and no tasklet the condition moves to truncates it. Returns the rewrite count."""
    expression = condition.as_expression if condition is not None else None
    if expression is None or not has_division(expression):
        return 0
    rewritten = astutils.unparse(true_integer_divisions(expression, types))
    if rewritten == astutils.unparse(expression):
        return 0
    condition.as_string = rewritten
    return 1


def true_condition_divisions(sdfg: SDFG) -> int:
    """:func:`divide_exactly` for every branch, loop, and interstate edge of ``sdfg`` (not nested SDFGs)."""
    types = condition_types(sdfg)
    count = sum(divide_exactly(edge.data.condition, types) for edge in sdfg.all_interstate_edges())
    for block in sdfg.all_control_flow_blocks():
        if isinstance(block, ConditionalBlock):
            count += sum(divide_exactly(condition, types) for condition, _ in block.branches)
        elif isinstance(block, LoopRegion):
            count += divide_exactly(block.loop_condition, types)
    return count


@transformation.explicit_cf_compatible
class NormalizeIntegerDivision(ppl.Pass):
    """Replace ``sympy.floor(a / b)`` with ``py_floor(a, b)`` wherever it can reach codegen, and an interstate assignment's ``/`` between integers with the truncation C computes.
    A condition's ``/`` between integers becomes an explicit true division."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Memlets | ppl.Modifies.Descriptors | ppl.Modifies.Nodes | ppl.Modifies.InterstateEdges

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        # A new floor can only arrive with new memlets, descriptors or nodes.
        return bool(modified & (ppl.Modifies.Memlets | ppl.Modifies.Descriptors | ppl.Modifies.Nodes))

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Normalize descriptors, map ranges, memlet subsets, interstate assignments and conditions, recursively."""
        count = 0
        for sub in sdfg.all_sdfgs_recursive():
            count += truncate_edge_divisions(sub)
            count += true_condition_divisions(sub)
            for desc in sub.arrays.values():
                count += normalize_descriptor(desc)
            for state in sub.states():
                for node in state.nodes():
                    if isinstance(node, nodes.MapEntry) and normalize_subset(node.map.range):
                        count += 1
                for edge in state.edges():
                    if edge.data is None:
                        continue
                    count += normalize_subset(edge.data.subset)
                    count += normalize_subset(edge.data.other_subset)
        return count or None
