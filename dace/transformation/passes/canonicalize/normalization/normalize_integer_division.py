# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""One spelling of integer division: ``py_floor(a, b)`` in subsets and descriptors, C truncation on interstate edges.

Symbolic code spells Python's ``a // b`` as ``py_floor(a, b)`` (see ``relax_int_floor``), but transformation code that applies
python's ``//`` to a compound sympy expression leaves ``sympy.floor(a / b)``, which codegen would emit as a float
division. An interstate assignment ``nb = (n + 255) / 256`` between integers compiles to C's truncating division, yet
every symbolic reader parses ``/`` as true division and distributes it (newdxx's block loop ran to the fraction
``ngm/256 + 511/256``): it is rewritten into the truncating spelling both readings agree on.
"""

import ast
from typing import Any

import sympy

from dace import SDFG, symbolic
from dace import data as dt
from dace.frontend.python import astutils
from dace.sdfg import nodes
from dace.sdfg.narrowing import as_expr
from dace.subsets import Range, Subset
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


@transformation.explicit_cf_compatible
class NormalizeIntegerDivision(ppl.Pass):
    """Replace ``sympy.floor(a / b)`` with ``py_floor(a, b)`` wherever it can reach codegen, and an interstate
    assignment's ``/`` between integers with the truncation C computes."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Memlets | ppl.Modifies.Descriptors | ppl.Modifies.Nodes | ppl.Modifies.InterstateEdges

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        # A new floor can only arrive with new memlets, descriptors or nodes.
        return bool(modified & (ppl.Modifies.Memlets | ppl.Modifies.Descriptors | ppl.Modifies.Nodes))

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Normalize descriptors, map ranges, memlet subsets and interstate assignments, recursively."""
        count = 0
        for sub in sdfg.all_sdfgs_recursive():
            count += truncate_edge_divisions(sub)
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
