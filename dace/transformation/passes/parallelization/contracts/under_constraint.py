# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Matchers for loops that are data-parallel only under an algebraic constraint.

Some loops are safe to map iff a symbolic quantity satisfies a side condition
that cannot be discharged at compile time. The condition is made explicit by
*specializing* the loop into ``if (constraint) { parallel Map } else { original
sequential loop }`` (see
:func:`~dace.transformation.passes.loop_specialization.specialize_loop_under_condition`):
a runtime value that satisfies the constraint takes the parallel path; one that
violates it still computes correctly on the sequential fallback -- ``if cond:
par else: seq``, never a silent miscompile and never an abort. The constraint
row of :class:`~dace.transformation.passes.parallelization.contracts.versioning.VersionUnderConstraintPremises`
reads the matchers in this module; this module owns no pass of its own.

This is the same conditional-parallelization shape as
:class:`~dace.transformation.passes.parallelization.contracts.guarded_scatter.ScatterToGuardedMaps`,
but the predicate here is an algebraic condition over loop symbols.

Constraint types:

* **``coeff != 0``** -- a write whose index has a *symbolic* coefficient on the
  loop variable: an in-place read-modify-write (``a[i * inc] = a[i * inc] + b[i]``;
  TSVC ``s171``) or a plain injective store (``dst[i * SSYM] = src[i] * scale``).
  In both cases the write is injective -- and the loop therefore data-parallel --
  exactly when that coefficient is nonzero; permissive :class:`LoopToMap` lifts
  the true branch to a plain (WCR-free, vectorizable) Map, while the else branch
  keeps the sequential loop for ``inc == 0`` / ``SSYM == 0``. A loop-carried
  recurrence (``aa[c*i] = aa[c*i - 1]``, the array read at a subset *other* than
  the one written) is deliberately excluded: a ``coeff != 0`` condition does not
  make that data-parallel.
"""

from copy import deepcopy as dcpy
from dataclasses import dataclass
from typing import TYPE_CHECKING

import sympy
from ordered_set import OrderedSet

from dace import SDFG, Memlet, data, dtypes, subsets, symbolic
from dace.optionals import required
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.propagation import propagate_memlet
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, LoopRegion, SDFGState
from dace.subsets import as_range
from dace.symbolic import as_expr
from dace.transformation.interstate.loop_to_map import loop_varying_symbols
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.canonicalize.normalization.normalize_wcr import with_wcr
from dace.transformation.passes.symbol_propagation import consistent_bindings, resolve_bindings

if TYPE_CHECKING:
    from dace.transformation.passes.parallelization.contracts.versioning import SegmentLoop


def zero_stride_symbol(condition: str) -> str | None:
    """Symbol name when ``condition`` is ``sym != 0``, else ``None``."""
    try:
        expr = symbolic.pystr_to_symbolic(condition)
    except Exception:  # pylint: disable=broad-exception-caught
        return None
    if not isinstance(expr, sympy.Ne):
        return None
    lhs, rhs = expr.args
    if rhs == 0 and isinstance(lhs, sympy.Symbol):
        return str(lhs)
    if lhs == 0 and isinstance(rhs, sympy.Symbol):
        return str(rhs)
    return None


def lift_zero_stride_reduction(conditional: ConditionalBlock, condition: str, owner: SDFG) -> bool:
    """When ``condition`` is ``sym != 0``, substitute ``sym = 0`` in the else arm and lift it to a parallel
    ``Reduce`` if the scalar-reduction row matches; otherwise leave the pinned sequential fallback untouched."""
    from dace.transformation.passes.loop_to_reduce import lift_scalar_reductions, matches_reduction  # import cycle

    sym_name = zero_stride_symbol(condition)
    if sym_name is None or len(conditional.branches) != 2:
        return False
    else_cond, seq_region = conditional.branches[1]
    if else_cond is not None or len(seq_region.nodes()) != 1:
        return False
    seq_loop = next(iter(seq_region.nodes()))
    if not isinstance(seq_loop, LoopRegion):
        return False

    # Decide on a substituted copy: the region is touched only once the lift is known to match
    probe = dcpy(seq_loop, {id(seq_loop.sdfg): seq_loop.sdfg})
    probe.replace_dict({sym_name: "0"})
    if not matches_reduction(probe, seq_region):
        return False
    seq_loop.replace_dict({sym_name: "0"})
    seq_loop.pinned_by = ""
    seq_loop.specialization_hint = ""
    if not lift_scalar_reductions(owner, only=[seq_loop]):
        raise RuntimeError(
            f"lift_scalar_reductions did not lift loop {seq_loop.label!r} although its substituted copy matched a reduction"
        )
    return True


def attached(block: ControlFlowBlock, sdfg: SDFG) -> bool:
    """Whether ``block`` and every region around it are still nodes of their parents, up to ``sdfg``."""
    while block is not sdfg:
        parent = block.parent_graph
        if parent is None or block not in parent.nodes():
            return False
        block = parent
    return True


@dataclass(slots=True)
class ScopeFacts:
    """Whole-SDFG facts the stride matcher reads, built on first use and valid until ``sdfg`` mutates."""

    sdfg: SDFG
    invariant: set[str] | None = None
    bindings: dict[str, str | None] | None = None

    def invariant_names(self) -> set[str]:
        if self.invariant is None:
            self.invariant = set(self.sdfg.free_symbols) | set(self.sdfg.constants_prop)
        return self.invariant

    def binding_table(self) -> dict[str, str | None]:
        if self.bindings is None:
            self.bindings = consistent_bindings(self.sdfg)
        return self.bindings


def symbolic_stride_condition(loop: LoopRegion, sdfg: SDFG, facts: ScopeFacts | None = None) -> str | None:
    """The parallel-validity condition for a symbolic-stride **injective write**: ``"(c) != 0"``.

    Admits an in-place read-modify-write (``a[c*i+d] = a[c*i+d] <op> ...``, TSVC ``s171``)
    or a plain store (``dst[c*i+d] = f(i)``); refuses a recurrence (``aa[c*i] = aa[c*i-1]``),
    which ``c != 0`` does not parallelize. Returns ``"(c) != 0"`` when exactly one such
    coefficient governs the body, else ``None``.

    :param loop: The candidate loop region.
    :param sdfg: The SDFG owning ``loop``'s arrays.
    :param facts: Cached whole-SDFG facts of an unmutated ``sdfg``; ``None`` builds fresh ones.
    :returns: The parallel-validity condition string, or ``None``.
    """
    found = stride_coefficients(loop, sdfg, facts)
    if found is None or len(set(found.values())) != 1:
        return None
    return f"({next(iter(found.values()))}) != 0"


def strided_targets(loop: LoopRegion, sdfg: SDFG, facts: ScopeFacts | None = None) -> set[str]:
    """The arrays ``symbolic_stride_condition`` proves injective: the only ones whose conflicts it answers for."""
    return set(stride_coefficients(loop, sdfg, facts) or ())


def stride_coefficients(loop: LoopRegion, sdfg: SDFG, facts: ScopeFacts | None = None) -> dict[str, str] | None:
    """Array -> symbolic coefficient of every injective symbolic-stride write of ``loop``, keyed by SPELLING: two
    writes can carry the same coefficient as two symbol instances. ``None`` when a write fails closed."""
    if facts is None:
        facts = ScopeFacts(sdfg)
    loop_var = symbolic.pystr_to_symbolic(loop.loop_variable)
    # (array, subset-string) pairs read from / written to non-transient arrays.
    # Resolve descriptors against each state's OWN SDFG -- ``loop.states()``
    # may descend into nested SDFGs whose data names are absent from ``sdfg``.
    reads: set = set()
    writes: dict = {}
    for state in loop.states():
        arrays = state.sdfg.arrays
        for e in state.edges():
            if e.data is None or e.data.is_empty() or e.data.subset is None:
                continue
            src_desc = arrays.get(e.src.data) if isinstance(e.src, nodes.AccessNode) else None
            if src_desc is not None and not src_desc.transient:
                reads.add((e.src.data, str(e.data.subset)))
            dst_desc = arrays.get(e.dst.data) if isinstance(e.dst, nodes.AccessNode) else None
            if dst_desc is not None and not dst_desc.transient:
                writes[(e.dst.data, str(e.data.subset))] = e.data.subset
    reads_by_arr: dict = {}
    for rarr, rkey in reads:
        reads_by_arr.setdefault(rarr, set()).add(rkey)
    # Symbols bound outside the loop -- a subset built only from these is genuinely
    # loop-invariant, and anything else is a relation the matcher failed to resolve.
    # Names, not symbol objects: ``SDFG.free_symbols`` is a set of strings. Built on first need.
    coeffs: dict[str, str] = {}
    varying = loop_varying_symbols(loop)
    for (arr, key), subset in writes.items():
        # Admit an injective write: either a same-subset read-modify-write
        # (``key`` is among the array's read subsets) or a plain store (the
        # array is not read at all here). Refuse when the array is read at a
        # subset OTHER than the one written -- that is a loop-carried
        # recurrence (``aa[c*i] = aa[c*i - 1]``) which a ``c != 0`` guard
        # cannot parallelize.
        if reads_by_arr.get(arr, set()) - {key}:
            continue
        for rb, re_, _ in subset.ndrange():
            if rb != re_:
                continue
            # ``in free_symbols`` and ``coeff`` go through symbol IDENTITY, and the subset's
            # instances come from a different source than the reparsed loop variable -- one
            # name, several instances, and both operations then quietly answer "not there".
            expr, lvar = symbolic.equalize_symbols_across(symbolic.pystr_to_symbolic(rb), loop_var)
            if lvar not in expr.free_symbols:
                # The loop variable may be hidden behind a promoted index symbol
                # (``a[__sym_i_times_inc]``), which SymbolPropagation binds but deliberately
                # does not substitute into the graph. Resolve the binding for the QUERY --
                # but only for a subset that actually carries an unexplained symbol, since
                # collecting the bindings walks every interstate edge.
                if not {str(sym) for sym in expr.free_symbols} - facts.invariant_names():
                    continue
                expr, lvar = symbolic.equalize_symbols_across(
                    resolve_bindings(expr, sdfg, bindings=facts.binding_table()), loop_var
                )
            if lvar not in expr.free_symbols:
                # Fail closed. A write whose index still carries a symbol this pass cannot
                # relate to the loop variable is NOT known to be loop-invariant -- it may well
                # be a data-dependent scatter -- and ``coeff() == 0`` must not be read as one.
                if {str(sym) for sym in expr.free_symbols} - facts.invariant_names():
                    return None
                continue
            # Injective for ``c != 0`` only when affine in the loop variable: ``c*i + i**2`` is not.
            affine = symbolic.affine_coefficients(as_expr(expr), as_expr(lvar))
            if affine is None:
                return None
            coeff = affine[0]
            # Symbolic (not provably numeric) nonzero coefficient only.
            if coeff == 0 or not required(coeff).free_symbols:
                continue
            # ``c != 0`` keeps ``c*i + d`` one-to-one only while ``d`` holds still: ``a[c*i + off[i]]`` and
            # ``a[c*i + j]`` over an inner ``j`` collide at ``c == 1``.
            if symbolic.free_symbol_names([affine[1]]).keys() & varying:
                return None
            # The guard runs before the loop, so ``c`` must hold still in it; and a second subset of the array can
            # land on this one under ``c != 0``: ``a[c*i]`` and ``a[c*i + 1]`` collide at ``c == 1``.
            if symbolic.free_symbol_names([coeff]).keys() & varying or sum(a == arr for a, _ in writes) > 1:
                return None
            coeffs.setdefault(arr, symbolic.symstr(coeff))
    return coeffs


@dataclass(frozen=True, slots=True)
class CarriedDistance:
    """The one carried dependence of a loop: iteration ``n`` reads (or, ``access`` ``"writes"``, also writes) the
    element of ``array`` that iteration ``source`` writes, ``distance`` apart in the index. The loop is parallel
    exactly when ``distance`` is 0 or reaches ``limit``, past every other iteration."""

    array: str
    distance: str
    limit: str
    source: str
    access: str = "reads"

    @property
    def condition(self) -> str:
        d, lim = self.distance, self.limit
        return f"(({d}) == 0) or (({d}) >= ({lim})) or (({d}) <= -({lim}))"

    def labels(self, flag: str | None, host: LoopRegion | None) -> tuple[str, str]:
        """The class lines of the parallel arm and of the fallback arm; ``flag`` holds the check, evaluated before
        the ``host`` loop."""
        d, lim = self.distance, self.limit if self.limit.isidentifier() else f"({self.limit})"
        check = "the runtime check"
        if flag is not None and host is not None:
            check = f"the runtime check {flag} (evaluated once, before the {host.loop_variable} loop)"
        return (
            f"parallel -- {check} found {d} == 0 or {d} >= {lim} or {d} <= -{lim}: no iteration {self.access} an "
            f"element of {self.array} another one writes",
            f"sequential -- {check} found {d} != 0 and -{lim} < {d} < {lim}: iteration n {self.access} the element "
            f"of {self.array} that iteration {self.source} writes; this arm keeps the order",
        )


def guarded_by(loop: LoopRegion, condition: str) -> bool:
    """Whether ``loop`` is the fallback of a version on ``condition`` itself, or on a flag saved from it: a second
    pass over the pipeline would version it again on the very test it failed."""
    tested = {symbolic.symstr(symbolic.pystr_to_symbolic(condition))}
    for edge in loop.sdfg.all_interstate_edges(recursive=False):
        for name, value in edge.data.assignments.items():
            if symbolic.symstr(symbolic.pystr_to_symbolic(value)) in tested:
                tested.add(name)
    block = loop.parent_graph
    while block is not None and not isinstance(block, SDFG):
        if isinstance(block, ConditionalBlock) and any(
            cond is not None and symbolic.symstr(symbolic.pystr_to_symbolic(cond.as_string)) in tested
            for cond, branch in block.branches
        ):
            return True
        block = block.parent_graph
    return False


def non_transient_accesses(
    loop: LoopRegion, per_access: bool = False
) -> tuple[dict[str, dict[str, subsets.Range]], dict[str, dict[str, subsets.Range]]]:
    """``(writes, reads)``: per non-transient array, its subsets in ``loop`` keyed by spelling.

    :param per_access: Take the accesses inside a map one by one, each propagated out of the map on its own, instead
                       of the hull the map's edge holds: two writes ``i - 1`` and ``lda + i - 1`` in a map over ``j``
                       stay two subsets, not one ``i - 1:lda + i``.
    """
    writes: dict[str, dict[str, subsets.Range]] = {}
    reads: dict[str, dict[str, subsets.Range]] = {}
    for state in loop.states():
        for e in state.edges():
            if e.data.is_empty():
                continue
            for node, table, subset, scope in (
                (e.src, reads, e.data.get_src_subset(e, state), e.dst),
                (e.dst, writes, e.data.get_dst_subset(e, state), e.src),
            ):
                if isinstance(node, nodes.AccessNode) and subset is not None:
                    desc = state.sdfg.arrays[node.data]
                    if desc.transient:
                        continue
                    found = [subset]
                    if per_access and isinstance(scope, (nodes.MapEntry, nodes.MapExit)):
                        found = access_subsets(state, e, desc, table is writes)
                    for each in found:
                        table.setdefault(node.data, {})[str(each)] = each
    return writes, reads


def access_subsets(
    state: SDFGState, edge: MultiConnectorEdge[Memlet], desc: data.Data, write: bool
) -> list[subsets.Range]:
    """The subsets of the accesses inside the map scope ``edge`` leaves or enters, each propagated out on its own."""
    found: list[subsets.Range] = []
    name = edge.data.data
    for leaf in state.memlet_tree(edge).leaves():
        # A copy names the other container (``h_slice[0] -> h[i - 1, j]``): its subset of ``name`` is the other one
        subset = leaf.data.subset if leaf.data.data == name else leaf.data.other_subset
        if subset is None:
            return [as_range(edge.data.subset)]
        memlet = Memlet(data=name, subset=dcpy(subset))
        scope = state.entry_node(leaf.src if write else leaf.dst)
        while scope is not None:
            memlet = propagate_memlet(state, memlet, scope, False, arr=desc)
            scope = state.entry_node(scope)
        found.append(as_range(memlet.subset))
    return found


def read_in_control_flow(loop: LoopRegion, array: str) -> bool:
    """Whether an interstate edge or a loop or branch condition inside ``loop`` reads ``array``."""
    arrays = loop.sdfg.arrays
    if any(m.data == array for e in loop.all_interstate_edges() for m in e.data.get_read_memlets(arrays)):
        return True
    return any(
        m.data == array
        for block in loop.all_control_flow_blocks()
        if isinstance(block, (LoopRegion, ConditionalBlock))
        for m in block.get_meta_read_memlets()
    )


def carried_distance(loop: LoopRegion) -> CarriedDistance | None:
    """The :class:`CarriedDistance` of a loop writing one array at one point ``a[c*i + d1]`` and reading it at one
    other point ``a[c*i + d2]``, or writing it at both and reading it nowhere else (QE ``h_psi``'s two spin halves
    ``hpsi(i, j)`` and ``hpsi(lda + i, j)``), with ``c`` a nonzero number and ``d2 - d1`` symbolic and fixed before
    the loop (``s[i + k] += s[i]``); ``None`` for any other shape. The other dimensions of the two points must
    match."""
    first, last = loop_analysis.get_init_assignment(loop), loop_analysis.get_loop_end(loop)
    stride = loop_analysis.get_loop_stride(loop)
    if first is None or last is None or stride is None or not (stride.is_number and stride > 0):  # type: ignore[union-attr]  # a loop stride is a sympy expression
        return None
    writes, reads = non_transient_accesses(loop, per_access=True)
    pairs: list[tuple[str, subsets.Range, subsets.Range, str]] = []
    for array, written in writes.items():
        other = [subset for key, subset in reads.get(array, {}).items() if key not in written]
        if len(written) == 1 and len(other) == 1:
            pairs.append((array, next(iter(written.values())), other[0], "reads"))
        elif len(written) == 2 and not other:
            first_written, second_written = written.values()
            pairs.append((array, first_written, second_written, "writes"))
    if len(pairs) != 1:
        return None
    array, write, read, access = pairs[0]
    if write.dims() != read.dims() or read_in_control_flow(loop, array):
        return None
    differ = [dim for dim in range(write.dims()) if str(write[dim]) != str(read[dim])]
    if len(differ) != 1:
        return None
    (wb, we, wstep), (rb, re_, rstep) = write[differ[0]], read[differ[0]]
    if wb != we or rb != re_:
        return None
    wexpr, rexpr, var = symbolic.equalize_symbols_across(
        symbolic.pystr_to_symbolic(wb), symbolic.pystr_to_symbolic(rb), symbolic.pystr_to_symbolic(loop.loop_variable)
    )
    affine = symbolic.affine_coefficients(wexpr, var)
    if affine is None or not affine[0].is_number or affine[0] == 0:
        return None
    distance = symbolic.simplify(rexpr - wexpr)
    varying = loop_varying_symbols(loop) | {loop.loop_variable}
    names = symbolic.free_symbol_names([distance]).keys()
    # A numeric distance is the static test's to decide; a varying one is no single runtime test
    if not names or names & varying or symbolic.free_symbol_names([affine[1]]).keys() & varying:
        return None
    # Two iterations at most ``limit - 1`` apart in the index: a longer distance never reaches another iteration
    limit = symbolic.simplify(abs(affine[0]) * (last - first) + 1)
    shown = -distance if distance.could_extract_minus_sign() else distance  # type: ignore[union-attr,operator]  # a distance is a sympy expression
    step = symbolic.simplify(distance / affine[0])
    source = f"n - {symbolic.symstr(-step)}" if step.could_extract_minus_sign() else f"n + {symbolic.symstr(step)}"  # type: ignore[union-attr,operator]  # a step is a sympy expression
    return CarriedDistance(array, symbolic.symstr(shown), symbolic.symstr(limit), source, access)


def segment_write(loop: LoopRegion, sdfg: SDFG) -> tuple[str, OrderedSet[str]] | None:
    """``(P, targets)`` when every write of ``loop`` to the ``targets`` (the arrays it writes at a subset that moves)
    lies in ``P[n] .. P[n + 1]`` for iteration ``n`` in one dimension, and the targets are read only where written;
    ``None`` for any other loop. The loop's start must be numeric or fixed and its stride 1."""
    if loop_analysis.get_loop_stride(loop) != 1 or loop_analysis.get_loop_end(loop) is None:
        return None
    if loop_analysis.get_init_assignment(loop) is None:
        return None
    # avoid an import cycle (versioning imports attached from this module)
    from dace.transformation.passes.parallelization.contracts.versioning import SegmentLoop

    analysis = SegmentLoop(sdfg, loop)
    writes, reads = non_transient_accesses(loop)
    pointers: OrderedSet[str] = OrderedSet()
    targets: OrderedSet[str] = OrderedSet()
    for array, written in writes.items():
        bounds = [segment_bounds(subset, analysis) for subset in written.values()]
        named = [bound for bound in bounds if bound]
        if not named:
            continue
        if len(named) != len(bounds) or set(reads.get(array, {})) - set(written):
            return None
        pointers.update(named)
        targets.add(array)
    if len(pointers) != 1 or next(iter(pointers)) in writes:
        return None
    return next(iter(pointers)), targets


def segment_bounds(subset: subsets.Range, analysis: "SegmentLoop") -> str | None:
    """The pointer ``P`` when a dimension of ``subset`` spans ``lo .. hi - 1`` with ``lo`` bound to ``P[n]`` and ``hi``
    to ``P[n + 1]`` for iteration ``n`` of ``analysis``'s loop."""
    for begin, end, step in subset.ndrange():
        low = analysis.pointer_binding(str(begin))
        top = analysis.pointer_binding(str(symbolic.simplify(end + 1)))
        if low is not None and top is not None and low[0] == top[0] and (low[1], top[1]) == (0, 1):
            return low[0]
    return None


def pointer_check_host(loop: LoopRegion, pointer: str, bounds: OrderedSet[str]) -> LoopRegion:
    """The outermost loop around ``loop`` (or ``loop`` itself) whose iterations write neither ``pointer`` nor a
    symbol of ``bounds``: a check of ``pointer`` before it holds for every run of ``loop`` inside."""
    host = loop
    region = loop.parent_graph
    while isinstance(region, LoopRegion) and region.loop_variable:
        if pointer in loop_analysis.written_names(region):
            break
        if any(name in bounds for name in (*loop_varying_symbols(region), region.loop_variable)):
            break
        host = region
        region = region.parent_graph
    return host


def nondecreasing_check(sdfg: SDFG, before: LoopRegion, pointer: str, low: str, high: str) -> str:
    """Count, in one parallel pass right before ``before``, the positions ``c`` in ``[low, high)`` where
    ``pointer[c + 1] < pointer[c]``; returns the new symbol holding the count."""
    count = sdfg.find_new_symbol(f"{pointer}_descents")
    sdfg.add_symbol(count, dtypes.int64)
    total, total_desc = sdfg.add_array(f"{count}_total", [1], dtypes.int64, transient=True, find_new_name=True)
    region = before.parent_graph
    scan = region.add_state_before(
        before, f"{count}_check", is_start_block=region.start_block is before, assignments={count: f"{total}[0]"}
    )
    zero = region.add_state_before(scan, f"{count}_zero", is_start_block=region.start_block is scan)
    # Dunder connector names: a kernel array may be called ``out``, ``lo`` or ``hi``
    init = zero.add_tasklet(f"{count}_zero", {}, {"__out": None}, "__out = 0")
    zero.add_edge(init, "__out", zero.add_write(total), None, Memlet(f"{total}[0]"))
    index = f"{count}_c"
    entry, exit_ = scan.add_map(f"{count}_scan", {index: f"{low}:{high}"})
    entry.specialization_hint = (
        f"runtime check: one pass over {pointer}[{low}:{high} + 1] (O(n)) counts the positions where {pointer} "
        f"decreases into {count}; the loops after it branch on {count}"
    )
    step = scan.add_tasklet(
        f"{count}_step", {"__lo": None, "__hi": None}, {"__out": None}, "__out = 1 if __hi < __lo else 0"
    )
    source = scan.add_read(pointer)
    scan.add_memlet_path(source, entry, step, dst_conn="__lo", memlet=Memlet(f"{pointer}[{index}]"))
    scan.add_memlet_path(source, entry, step, dst_conn="__hi", memlet=Memlet(f"{pointer}[{index} + 1]"))
    scan.add_memlet_path(
        step, exit_, scan.add_write(total), src_conn="__out", memlet=with_wcr(Memlet(f"{total}[0]"), "+")
    )
    return count


# dace-fortran at DACE_FORTRAN_REF (.github/workflows/dace-fortran-ci.yml) imports the pass by this name
def __getattr__(name: str):
    if name == "ParallelizeUnderConstraint":
        from dace.transformation.passes.parallelization.contracts.versioning import VersionUnderConstraintPremises

        return VersionUnderConstraintPremises
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CarriedDistance",
    "ScopeFacts",
    "attached",
    "carried_distance",
    "drop_block",
    "guarded_by",
    "invariant_branch_storing",
    "lift_zero_stride_reduction",
    "nondecreasing_check",
    "pointer_check_host",
    "segment_write",
    "stride_coefficients",
    "strided_targets",
    "symbolic_stride_condition",
    "zero_stride_symbol",
]


def invariant_branch_storing(loop: LoopRegion, container: str) -> tuple[int, str] | None:
    """The position in ``loop.all_control_flow_blocks()`` of the one-branch conditional of ``loop`` that holds every
    store to ``container`` in the loop, and its condition; ``None`` unless the loop leaves that condition unchanged:
    no symbol it reads varies in the loop and no container it reads is written there."""
    blocks = list(loop.all_control_flow_blocks())
    holders = [
        block
        for block in blocks
        if isinstance(block, SDFGState)
        and any(dn.data == container and block.in_degree(dn) > 0 for dn in block.data_nodes())
    ]
    if not holders:
        return None
    guards: OrderedSet[ConditionalBlock] = OrderedSet()
    # Find the conditional that guards each store of the container
    for state in holders:
        region = state.parent_graph
        # Climb to the nearest conditional inside the loop
        while region is not loop and not isinstance(region, ConditionalBlock):
            region = region.parent_graph
        if region is loop:
            return None
        assert isinstance(region, ConditionalBlock)
        guards.add(region)
    if len(guards) != 1:
        return None
    guard = guards.pop()
    if len(guard.branches) != 1 or guard.branches[0][0] is None:
        return None
    condition = guard.branches[0][0]
    names = {str(name) for name in condition.get_free_symbols()}
    written = {
        dn.data for block in blocks if isinstance(block, SDFGState) for dn in block.data_nodes() if block.in_degree(dn)
    }
    if names & (loop_varying_symbols(loop) | {loop.loop_variable} | written):
        return None
    return blocks.index(guard), condition.as_string


def drop_block(block: ControlFlowBlock) -> None:
    """Replace ``block`` with an empty state on the same edges."""
    graph = block.parent_graph
    state = graph.add_state(f"{block.label}_dropped", is_start_block=graph.start_block is block)
    # The empty state takes over the block's in-edges
    for edge in graph.in_edges(block):
        graph.add_edge(edge.src, state, edge.data)
    # The empty state takes over the block's out-edges
    for edge in graph.out_edges(block):
        graph.add_edge(state, edge.dst, edge.data)
    graph.remove_node(block)
