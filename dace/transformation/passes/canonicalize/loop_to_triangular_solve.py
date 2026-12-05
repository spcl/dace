# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Lift a hand-written forward or back substitution to a ``TriangularSolve`` node.

One iteration of the loop must store exactly row ``k`` of the solution ``x`` (all of its columns for a multi-RHS
solve), as

    x[k] = (b[k] - sum_{t in T(k)} op(A)[k, t] * x[t]) / op(A)[k, k]      (no division with a unit diagonal)

with ``k`` the loop variable climbing (``T(k) = 0 .. k-1``, a lower ``op(A)``) or its mirror ``n - 1 - i`` falling
(``T(k) = k+1 .. n-1``, an upper one), ``op(A)[k, t]`` either ``A[k, t]`` or ``A[t, k]``, ``x[t]`` the value an
earlier iteration stored, and ``b`` the right-hand side -- ``x`` itself for the in-place spelling. The npbench slice
form (``L[i, :i] @ x[:i]``), the scalar accumulation loop and the multi-RHS nest all summarize to this value
(:func:`~dace.transformation.passes.canonicalize.loop_iteration_value.summarize`); any other store, an extra
output, or a read of something the loop also writes is refused.
"""

import itertools
from typing import Any, NamedTuple

import sympy

from dace import SDFG, properties
from dace import data as dt
from dace.sdfg.state import ControlFlowRegion, LoopRegion
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.canonicalize.loop_iteration_value import (
    AxisKind,
    Refused,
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


class Substitution(NamedTuple):
    """A recognized substitution: ``op(matrix) solution = rhs``, the triangle of ``matrix`` it reads."""

    matrix: str
    rhs: str
    solution: str
    lower: bool
    trans: int
    unit_diagonal: bool


def plain_array(sdfg: SDFG, name: str) -> dt.Array | None:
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


@properties.make_properties
@explicit_cf_compatible
class LoopToTriangularSolve(ppl.Pass):
    """Lift a hand-written forward or back substitution to a ``TriangularSolve`` node (the module docstring)."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.Nodes | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & ppl.Modifies.CFG)

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        count = 0
        loops = [
            (region, block)
            for region in sdfg.all_control_flow_regions(recursive=True)
            for block in region.nodes()
            if isinstance(block, LoopRegion)
        ]
        for parent, loop in loops:
            if loop not in parent.nodes():
                continue  # inside a loop an earlier lift spliced out
            found = match_triangular_solve(parent.sdfg, loop)
            if found is not None:
                replace(parent, loop, found)
                count += 1
        return count or None


def replace(parent: ControlFlowRegion, loop: LoopRegion, found: Substitution) -> None:
    """Splice the recognized loop out for one ``TriangularSolve``."""
    from dace.libraries.linalg.nodes.triangular_solve import TriangularSolve  # the library imports transformations

    sdfg = parent.sdfg
    state = replace_loop_with_state(parent, loop, loop.label + "_trsv")
    node = TriangularSolve(loop.label + "_trsv", found.lower, found.trans, found.unit_diagonal)
    state.add_node(node)
    state.add_edge(state.add_read(found.matrix), None, node, "_a", full_memlet(sdfg, found.matrix))
    state.add_edge(state.add_read(found.rhs), None, node, "_b", full_memlet(sdfg, found.rhs))
    state.add_edge(node, "_x", state.add_write(found.solution), None, full_memlet(sdfg, found.solution))


__all__ = ["LoopToTriangularSolve", "Substitution", "match_triangular_solve"]
