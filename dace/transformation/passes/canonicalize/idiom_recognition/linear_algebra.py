# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Solves and factorizations: the linear-algebra nests that stay library nodes.

A substitution nest computing forward or back substitution becomes one ``TriangularSolve`` node; an LU
elimination nest without pivoting becomes one ``GetrfNoPivot`` node. Both are the two rows of this family.
They run BEFORE the einsum lift, which would otherwise take the inner product out of the nest.
"""

import enum
import itertools
from typing import Any, NamedTuple

import sympy

from dace import SDFG, properties
from dace import data as dt
from dace.libraries.lapack.nodes.getrf_nopivot import GetrfNoPivot
from dace.libraries.linalg.nodes.triangular_solve import TriangularSolve
from dace.sdfg import nodes
from dace.sdfg.state import ControlFlowRegion, LoopRegion
from dace.transformation import pass_pipeline as ppl
from dace.transformation.interstate.multistate_inline import InlineMultistateSDFG
from dace.transformation.passes.canonicalize.idiom_recognition.candidates import (
    candidate_loops,
    index_loops,
    outer_loop_candidates,
)
from dace.transformation.passes.canonicalize.loop_iteration_value import (
    AxisKind,
    Domain,
    Refused,
    Summary,
    canonical,
    full_memlet,
    leaf,
    leaves,
    own_indices,
    plain,
    read_array,
    replace_loop_with_state,
    same,
    summarize,
    transients_dead_outside,
)
from dace.transformation.transformation import explicit_cf_compatible


class Row(enum.Enum):
    """The linear-algebra row a nest lifts to."""

    TRIANGULAR_SOLVE = 1
    GETRF_NOPIVOT = 2


class Substitution(NamedTuple):
    """A recognized substitution: ``op(matrix) solution = rhs``, the triangle of ``matrix`` it reads."""

    matrix: str
    rhs: str
    solution: str
    lower: bool
    trans: int
    unit_diagonal: bool


def plain_array(sdfg: SDFG, name: str) -> dt.Array | None:
    """The plain array ``name`` holds, else ``None`` for a view, reference, or missing descriptor."""
    desc = sdfg.arrays.get(name)
    if not isinstance(desc, dt.Array) or isinstance(desc, (dt.View, dt.Reference)):
        return None
    return desc


def expected_value(
    matrix: str,
    rhs: str,
    solution: str,
    k: sympy.Expr,
    column: tuple,
    n: sympy.Expr,
    rising: bool,
    trans: int,
    unit: bool,
) -> sympy.Expr:
    """Row ``k`` of the substitution (the module docstring), for one choice of the operands and flags."""
    t = sympy.Symbol("__tri_t")

    def entry(row: sympy.Expr, col: sympy.Expr) -> sympy.Expr:
        return leaf(matrix, (col, row) if trans else (row, col))

    lo, hi = (sympy.S.Zero, k - 1) if rising else (k + 1, n - 1)
    total = leaf(rhs, (k, *column)) - sympy.Sum(entry(k, t) * leaf(solution, (t, *column)), (t, lo, hi))
    return total if unit else total / entry(k, k)


def match_triangular_solve(sdfg: SDFG, loop: LoopRegion) -> Substitution | None:
    """The substitution ``loop`` computes, or ``None``."""
    try:
        summary = summarize(sdfg, loop)
    except Refused:
        return None
    x = plain_array(sdfg, summary.output)
    if x is None or len(x.shape) not in (1, 2) or len(summary.domains) != 1:
        return None
    n = plain(x.shape[0])
    if not same(summary.extent, n):
        return None
    (domain,) = summary.domains
    if domain.axes[0].kind is not AxisKind.FIXED:
        return None
    column: tuple = ()
    if len(x.shape) == 2:
        axis = domain.axes[1]
        if axis.kind is not AxisKind.RANGE or not same(axis.lo, 0) or not same(axis.hi, plain(x.shape[1]) - 1):
            return None
        column = (domain.index[1],)
    reads = {read_array(r) for r in leaves(domain.value)}
    matrices = [
        m for m in reads if (d := plain_array(sdfg, m)) is not None and len(d.shape) == 2 and m != summary.output
    ]
    matrices = [m for m in matrices if all(same(plain(s), n) for s in sdfg.arrays[m].shape)]
    rhss = [
        r
        for r in reads
        if (d := plain_array(sdfg, r)) is not None and list(map(plain, d.shape)) == list(map(plain, x.shape))
    ]
    if any(name in summary.written and name != summary.output for name in reads):
        return None
    if not transients_dead_outside(sdfg, loop, summary):
        return None
    try:
        value = canonical(domain.value)
        for (k, rising), matrix, rhs, trans, unit in itertools.product(
            own_indices(summary), matrices, rhss, (0, 1), (False, True)
        ):
            if not same(domain.index[0], k):
                continue
            want = expected_value(matrix, rhs, summary.output, k, column, n, rising, trans, unit)
            if same(value, canonical(want)):
                # ``op(A)`` is lower when ``k`` climbs; ``A`` itself is the other triangle when transposed
                return Substitution(matrix, rhs, summary.output, rising != bool(trans), trans, unit)
    except Refused:
        return None
    return None


def spans(domain: Domain, axis: int, lo: Any, hi: Any) -> bool:
    """Whether ``domain`` covers ``lo .. hi`` along ``axis`` as a whole range."""
    a = domain.axes[axis]
    return a.kind is AxisKind.RANGE and same(a.lo, lo) and same(a.hi, hi)


def at(domain: Domain, axis: int, value: Any) -> bool:
    """Whether ``domain`` fixes ``axis`` at ``value``."""
    a = domain.axes[axis]
    return a.kind is AxisKind.FIXED and same(a.lo, value)


def is_elimination_step(summary: Summary, k: Any, n: Any) -> bool:
    """Whether the summarized iteration is elimination step ``k`` of an ``n x n`` matrix (the module docstring)."""
    a = summary.output
    column = [d for d in summary.domains if spans(d, 0, k + 1, n - 1) and at(d, 1, k)]
    trailing = [d for d in summary.domains if spans(d, 0, k + 1, n - 1) and spans(d, 1, k + 1, n - 1)]
    if len(summary.domains) != 2 or len(column) != 1 or len(trailing) != 1:
        return False
    pivot = leaf(a, (k, k))
    i = column[0].index[0]
    if not same(canonical(column[0].value), canonical(leaf(a, (i, k)) / pivot)):
        return False
    i, j = trailing[0].index
    update = leaf(a, (i, j)) - leaf(a, (i, k)) * leaf(a, (k, j)) / pivot
    return same(canonical(trailing[0].value), canonical(update))


def match_getrf_nopivot(sdfg: SDFG, loop: LoopRegion) -> str | None:
    """The array ``loop`` factors in place without pivoting, or ``None``."""
    try:
        summary = summarize(sdfg, loop)
    except Refused:
        return None
    desc = sdfg.arrays[summary.output]
    if len(desc.shape) != 2 or not isinstance(desc, dt.Array) or isinstance(desc, (dt.View, dt.Reference)):
        return None
    n = plain(desc.shape[0])
    if not same(plain(desc.shape[1]), n):
        return None
    if not (same(summary.extent, n) or same(summary.extent, n - 1)):
        return None
    try:
        if not any(rising and is_elimination_step(summary, k, n) for k, rising in own_indices(summary)):
            return None
    except Refused:
        return None
    if not transients_dead_outside(sdfg, loop, summary):
        return None
    return summary.output


def replace_triangular_solve(parent: ControlFlowRegion, loop: LoopRegion, found: Substitution) -> None:
    """Splice the recognized loop out for one ``TriangularSolve``."""
    sdfg = parent.sdfg
    state = replace_loop_with_state(parent, loop, loop.label + "_trsv")
    node = TriangularSolve(loop.label + "_trsv", found.lower, found.trans, found.unit_diagonal)
    state.add_node(node)
    state.add_edge(state.add_read(found.matrix), None, node, "_a", full_memlet(sdfg, found.matrix))
    state.add_edge(state.add_read(found.rhs), None, node, "_b", full_memlet(sdfg, found.rhs))
    state.add_edge(node, "_x", state.add_write(found.solution), None, full_memlet(sdfg, found.solution))


def replace_getrf_nopivot(parent: ControlFlowRegion, loop: LoopRegion, array: str, expand: bool) -> None:
    """Splice the recognized nest out for a ``GetrfNoPivot`` on ``array``; with ``expand``, inline its pure nest."""
    sdfg = parent.sdfg
    state = replace_loop_with_state(parent, loop, loop.label + "_getrf_nopivot")
    node = GetrfNoPivot(loop.label + "_getrf_nopivot")
    state.add_node(node)
    state.add_edge(state.add_read(array), None, node, "_x", full_memlet(sdfg, array))
    state.add_edge(node, "_x", state.add_write(array), None, full_memlet(sdfg, array))
    if not expand:
        return
    node.implementation = "pure"
    node.expand(sdfg, state)
    (nested,) = [n for n in state.nodes() if isinstance(n, nodes.NestedSDFG)]
    # Refused only for a shape the lift never produces (a view, an in-scope node); the nested nest stays correct.
    if InlineMultistateSDFG.can_be_applied_to(sdfg, nested_sdfg=nested):
        InlineMultistateSDFG.apply_to(sdfg, nested_sdfg=nested, verify=False, save=False)


def classify_getrf(sdfg: SDFG, loop: LoopRegion) -> str | None:
    """The factored array when ``loop`` is the GETRF_NOPIVOT row, else ``None``."""
    return match_getrf_nopivot(sdfg, loop)


def classify_trsv(sdfg: SDFG, loop: LoopRegion) -> Substitution | None:
    """The substitution when ``loop`` is the TRIANGULAR_SOLVE row, else ``None``."""
    return match_triangular_solve(sdfg, loop)


@properties.make_properties
@explicit_cf_compatible
class LiftLinearAlgebra(ppl.Pass):
    """Lift linear-algebra nests to library nodes, one row at a time (the module docstring)."""

    CATEGORY: str = "Canonicalization"

    target = properties.Property(dtype=str, default="cpu", desc="'cpu' expands the lifted getrf to its pure nest")

    def __init__(self, target: str = "cpu") -> None:
        super().__init__()
        self.target = target

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.Nodes | ppl.Modifies.Memlets | ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & ppl.Modifies.CFG)

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Lift every factorization then every substitution, in recognize order. Returns the lift count."""
        count = 0
        for parent, loop in outer_loop_candidates(sdfg, pipeline_results):
            if loop not in parent.nodes():
                continue  # inside a nest an earlier lift spliced out
            array = classify_getrf(parent.sdfg, loop)
            if array is not None:
                replace_getrf_nopivot(parent, loop, array, expand=self.target == "cpu")
                count += 1
        # The factorization splices nests out, so the substitution sees the current graph, as in recognize.
        loops = index_loops(sdfg) if count else candidate_loops(sdfg, pipeline_results)
        for entry in loops:
            parent, loop = entry.parent, entry.loop
            if loop not in parent.nodes():
                continue  # inside a loop an earlier lift spliced out
            found = classify_trsv(parent.sdfg, loop)
            if found is not None:
                replace_triangular_solve(parent, loop, found)
                count += 1
        return count or None


__all__ = [
    "LiftLinearAlgebra",
    "Row",
    "Substitution",
    "classify_getrf",
    "classify_trsv",
    "match_getrf_nopivot",
    "match_triangular_solve",
]
