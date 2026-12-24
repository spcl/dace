# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Push a loop-invariant guarding conditional into the loop body.

``if c: { prep; for i: body }`` becomes ``for i: { if c: { prep; body } }``
so later fission/fusion can cross the conditional. Applied to a fixpoint, so a stack of nested
guards (``if c1: if c2: for i: ...``) is pushed in one level at a time --
including conditions the frontend materializes via loop-invariant prep
states and interstate-edge assignments. Conservative: it only fires on a
linear ``[prep..., loop]`` branch with a provably loop-invariant condition
and prep (no dependence on the loop variable, no clobber of loop-written
data); anything else is a no-op.

Free-state (imperfect-nest) case
--------------------------------
A frontend imperfect nest -- ``if c: { for j: body1 ; s }`` where ``s`` is a
bare ``SDFGState`` sibling of the loop, not its prep -- does not match the
``[prep..., one loop]`` shape. For such a heterogeneous branch body (a linear
chain of ``LoopRegion`` and bare ``SDFGState`` blocks, with at least one of
each) the guard is *distributed*: every bare state is wrapped in a trivial
single-iteration ``LoopRegion`` so the whole body is loops, then a copy of
the guard is pushed into each loop's body. This drops nothing -- the entire
subgraph stays guarded, one duplicated guard per sibling -- and is value-
preserving for a single-branch (no-else) guard whose condition is invariant
w.r.t. every sibling loop: guard true => every sibling runs (as before),
guard false => none runs (as before). The single-iteration wrappers are
spliced back out by the canonicalize pipeline's ``TrivialLoopElimination``
stage before ``LoopToMap``. Because the guard always
sits inside a loop (a real sibling loop, or the trivial wrapper of a bare
sibling), no top-level ``ConditionalBlock`` is ever produced -- so the path
fires regardless of nesting level (including a top-level guarded body).

Interstate-edge assignments on the branch chain are **not** duplicated into
the per-sibling guards, so they would execute unconditionally -- incorrect.
The pass therefore refuses (no-op) on any region carrying an interstate-edge
assignment and emits a loud warning so the dropped opportunity is visible.
"""

import copy
import warnings
from typing import Any

from ordered_set import OrderedSet

import dace.symbolic
from dace import SDFG, Memlet, data, properties, subsets
from dace.optionals import required
from dace.properties import CodeBlock
from dace.sdfg import nodes, propagation
from dace.sdfg.sdfg import InterstateEdge, memlets_in_ast
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, ControlFlowRegion, LoopRegion, SDFGState, SymbolResolver
from dace.symbolic import as_expr
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.dataflow.wcr_conversion import injective_entries
from dace.transformation.interstate.block_fusion import splice_empty_state
from dace.transformation.interstate.state_fusion import keep_start_block
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.analysis.loop_analysis import upward_exposed_reads
from dace.transformation.passes.canonicalize.guard_values import scalar_loads
from dace.transformation.passes.loop_fission import linear_blocks


def _free(expr: str) -> set:
    """Free symbol names of a Python/condition expression string."""
    try:
        return {str(s) for s in dace.symbolic.pystr_to_symbolic(expr).free_symbols}
    except Exception:
        return set()


def scatters_injectively(loop: LoopRegion) -> bool:
    """Whether ``loop`` stores through an index it loads from an array whose entries the array facts hold pairwise
    distinct, at an argument naming its loop variable: QE ``addusxx_g``'s ``nl_index = nl[ig]`` then
    ``rhoc[nl_index] += ...`` under ``if ityp[na] == nt``. Each iteration of such a loop owns the element it updates,
    so with the guard inside, the loop joins the nest around it and owns the scatter alone, which needs no atomic
    (:mod:`~dace.transformation.passes.analysis.owner_axes`); with the guard outside, the nest's other axes run in
    parallel around it and every update conflicts."""
    lvar = str(loop.loop_variable)
    regions = list(loop.all_control_flow_regions(recursive=True))
    # Cheapest first: an assignment that subscripts something, then the stores through it, then the facts
    loads = [
        (cfg, edge, symbol, value)
        for cfg in regions
        for edge in cfg.edges()
        for symbol, value in edge.data.assignments.items()
        if "[" in value
    ]
    if not loads:
        return False
    stored_at = {
        str(s)
        for cfg in regions
        for st in cfg.nodes()
        if isinstance(st, SDFGState)
        for e in st.edges()
        if isinstance(e.dst, nodes.AccessNode) and e.data.data == e.dst.data and e.data.subset is not None
        for s in e.data.subset.free_symbols
    }
    for cfg, edge, symbol, value in loads:
        if symbol not in stored_at:
            continue
        load = dace.symbolic.pystr_to_symbolic(value)
        if not isinstance(load, dace.symbolic.Subscript) or len(load.args) != 2:
            continue
        if lvar in {str(s) for s in load.args[1].free_symbols} and injective_entries(
            cfg.sdfg, edge.src, str(load.args[0])
        ):
            return True
    return False


def enclosed_in_loop(cb: ConditionalBlock) -> bool:
    """Whether ``cb`` sits inside a ``LoopRegion``, directly or under enclosing single-branch conditionals, so moving
    ``cb`` into its inner loops can perfect that enclosing loop nest."""
    block: ControlFlowBlock | None = cb.parent_graph
    while block is not None and not isinstance(block, SDFG):
        if isinstance(block, LoopRegion):
            return True
        if isinstance(block, ConditionalBlock) and len(block.branches) != 1:
            return False
        block = block.parent_graph
    return False


def pays(cb: ConditionalBlock, loops: list[LoopRegion]) -> bool:
    """Whether moving ``cb`` into ``loops`` can pay: ``cb`` is inside a loop nest (directly or under enclosing
    single-branch guards, so the move perfects the nest), a loop beside ``cb`` runs one of their ranges, so fission
    and fusion can join the two, or one of ``loops`` scatters injectively along its variable
    (:func:`scatters_injectively`). A top-level guard alone around its loops stays: inside, it splits the loop body it
    guards and keeps the body's temporaries (velocity's ``z_w_v`` under ``if not lvn_only``)."""
    parent = cb.parent_graph
    if enclosed_in_loop(cb):
        return True
    ranges = [r for r in (loop_analysis.loop_range(lp) for lp in loops) if r is not None]
    for block in parent.nodes():
        if block is cb or not isinstance(block, LoopRegion):
            continue
        other = loop_analysis.loop_range(block)
        # Bounds are values, not lengths: a start of 0 assumed positive makes the solver raise
        if other is not None and any(
            all(dace.symbolic.equal(a, b, is_length=False) is True for a, b in zip(other, r)) for r in ranges
        ):
            return True
    return any(scatters_injectively(lp) for lp in loops)


def match_guard(
    cb: ConditionalBlock, payoff: bool = False, block_symbols: dict[ControlFlowBlock, set[str]] | None = None
) -> tuple[ConditionalBlock, CodeBlock, ControlFlowRegion] | None:
    """Match ``cb`` as a guard over (loop-invariant prep then) a loop.

    :param cb: The conditional block to match.
    :param block_symbols: The symbols of the blocks seen so far, see :func:`symbol_use_sites`.
    :returns: ``(cb, condition, region)`` or ``None``.
    """
    if len(cb.branches) != 1:
        return None
    cond, region = cb.branches[0]
    if cond is None or not isinstance(region, ControlFlowRegion):
        return None  # single branch, real condition, no else
    order = linear_blocks(region, allow_assignments=True)
    # A while loop's exit reads what its body changes: a false guard would leave it spinning
    if order is None or not isinstance(order[-1], LoopRegion) or not order[-1].loop_variable:
        return None
    loop = order[-1]
    if payoff and not pays(cb, [loop]):
        return None
    prep = order[:-1]
    if any(not isinstance(p, SDFGState) for p in prep):
        return None
    lvar = str(loop.loop_variable)
    loop_w = loop_analysis.written_names(loop)
    cfree = {str(s) for s in cond.get_free_symbols()}
    if lvar in cfree or (cfree & loop_w):
        return None  # condition loop-invariant
    # Prep states + the chain's edge assignments must be loop-invariant:
    # not depend on the loop var, not clobber loop-written data. They must
    # also not *produce* anything the loop's own bounds consume: _move sinks
    # the prep into the loop body, so a prep that computes a bound (e.g. a
    # materialized ``LEN_1D_minus_k = LEN_1D - k`` feeding ``i < LEN_1D_minus_k``)
    # would leave that bound uninitialized at the first condition check.
    bound_syms = loop_analysis.loop_header_names(loop)
    bad = False
    for p in prep:
        acc = {n.data for n in p.nodes() if isinstance(n, nodes.AccessNode)}
        if lvar in acc or (_state_writes(p) & loop_w) or (_state_writes(p) & bound_syms):
            bad = True
        # ``_move`` re-runs the prep every iteration, so a prep that READS what the loop
        # writes is not idempotent (subset_sum re-snapshots ``prev[:] = ways`` mid-update).
        if _state_reads(p) & loop_w:
            bad = True
        # Nor may it multiply real work by the trip count: dbcsr's block product ahead of its scatter loops
        if any(isinstance(n, nodes.LibraryNode) for n in p.nodes()):
            bad = True
    # Also idempotent w.r.t. itself. Staged computation is fine; an UPWARD-EXPOSED read of a
    # container the chain then updates applies the update N times (eigh's ``bw``).
    exposed, defined = set(), set()
    for p in prep:
        exposed |= upward_exposed_reads(p) - defined
        defined |= _state_writes(p)
    if exposed & defined:
        bad = True
    for e in region.edges():
        for lhs, rhs in e.data.assignments.items():
            if lhs in loop_w or lhs in bound_syms or lvar in _free(rhs) or (_free(rhs) & loop_w):
                bad = True
            if lhs in _free(rhs):
                bad = True  # self-referential: accumulates over iterations
        # The edge runs once ahead of the loop now, and in every iteration afterwards
        if any(body_may_overwrite(region, loop, r) for r in e.data.get_read_memlets(cb.sdfg.arrays)):
            bad = True
    if bad:
        return None
    # The prep now runs under the guard in every iteration, so what it writes must leave the guard's value alone, and
    # must not be needed after a loop that runs no iteration
    prep_written = {name for p in prep for name in _state_writes(p)}
    prep_written.update(lhs for e in region.edges() for lhs in e.data.assignments)
    if prep_written & cfree or read_when_loop_is_empty(cb, loop, prep_written):
        return None
    # The moved loop runs under a false guard too: its counter must not leak where the old value was read
    uses = loop_analysis.symbol_use_sites(cb.sdfg, block_symbols)
    if loop_analysis.counter_used_outside_loop(lvar, loop, cb.sdfg, *uses):
        return None
    return cb, cond, region


def _state_writes(st: SDFGState) -> set:
    """Data containers written in ``st``."""
    return {n.data for n in st.nodes() if isinstance(n, nodes.AccessNode) and st.in_degree(n) > 0}


def _state_reads(st: SDFGState) -> set:
    """Data containers read in ``st``."""
    return {n.data for n in st.nodes() if isinstance(n, nodes.AccessNode) and st.out_degree(n) > 0}


def read_when_loop_is_empty(cb: ConditionalBlock, loop: LoopRegion, names: set[str]) -> bool:
    """Whether a value of ``names`` is read past ``cb`` although ``loop`` may run no iteration, which would skip them.

    :param cb: The guard whose subtree holds ``loop``.
    :param loop: The loop the guard's prep moves into.
    :param names: The containers and symbols the prep writes.
    """
    if not names:
        return False
    sdfg = cb.sdfg
    if any(name in sdfg.arrays and not sdfg.arrays[name].transient for name in names):
        return not provably_nonempty(loop)
    inside = {id(block) for region in cb.all_control_flow_regions() for block in region.nodes()}
    live = bool(names & reads_outside(cb)) or any(
        id(state) not in inside and not names.isdisjoint(node.data for node in state.data_nodes())
        for state in sdfg.states()
    )
    return live and not provably_nonempty(loop)


def provably_nonempty(loop: LoopRegion) -> bool:
    """Whether ``loop`` runs at least one iteration, by a nonnegativity proof over its parsed header.

    An unknown answer (a free symbolic bound with no sign fact) is ``False``.
    """
    init = loop_analysis.get_init_assignment(loop)
    end = loop_analysis.get_loop_end(loop)
    stride = loop_analysis.get_loop_stride(loop)
    if init is None or end is None or stride is None:
        return False
    step = dace.symbolic.pystr_to_symbolic(stride)
    facts = loop.sdfg.facts()
    span = as_expr(dace.symbolic.pystr_to_symbolic(end)) - as_expr(dace.symbolic.pystr_to_symbolic(init))
    for sign, diff in ((dace.symbolic.Predicate.POSITIVE, span), (dace.symbolic.Predicate.NEGATIVE, -span)):
        if dace.symbolic.ask(dace.symbolic.predicate_relation(sign, step), facts) is dace.symbolic.Truth.TRUE:
            return dace.symbolic.provably_nonnegative(dace.symbolic.simplify(diff), facts)
    return False


def reads_outside(cb: ConditionalBlock) -> OrderedSet[str]:
    """Names read anywhere in ``cb``'s SDFG outside ``cb``'s own subtree.

    A prep name in this set is still live once the guard has moved, so its definition cannot
    follow the guard down into a loop body.

    :param cb: The guard whose subtree is left out of the sweep.
    :returns: The names read by every other block, edge, loop bound, branch condition and data
              descriptor of the same SDFG.
    """
    sd = cb.sdfg
    inside = {id(r) for r in cb.all_control_flow_regions(recursive=False)}
    reads: OrderedSet[str] = OrderedSet()
    for region in sd.all_control_flow_regions(recursive=False):
        if id(region) in inside:
            continue
        if isinstance(region, LoopRegion):
            reads |= loop_analysis.loop_header_names(region)
        elif isinstance(region, ConditionalBlock):
            for branch_cond, _branch in region.branches:
                if branch_cond is not None:
                    reads |= {str(s) for s in branch_cond.get_free_symbols()}
        for blk in region.nodes():
            if isinstance(blk, SDFGState):
                reads |= {str(s) for s in blk.free_symbols}
        for e in region.edges():
            if not e.data.is_unconditional():
                reads |= {str(s) for s in e.data.condition.get_free_symbols()}
            for rhs in e.data.assignments.values():
                reads |= _free(rhs)
    for desc in sd.arrays.values():
        reads |= {str(s) for s in desc.free_symbols}
    return reads


def body_may_overwrite(region: ControlFlowRegion, loop: LoopRegion, read: Memlet) -> bool:
    """Whether some iteration of ``loop`` writes the location ``read`` names.

    Every state of ``region`` ends up inside the loop body, so each of its writes happens once
    per iteration; propagating one over the loop's own range turns that per-iteration subset into
    the whole-loop footprint, which is what a loop-invariant read has to miss. A footprint that
    does not come back provably disjoint counts as a hit.

    :param region: The guarded region whose blocks become the loop body.
    :param loop: The loop the guard is entering.
    :param read: The read whose location must survive the whole loop unchanged.
    :returns: ``True`` unless the read location is provably never written.
    """
    desc = loop.sdfg.arrays.get(read.data)
    start = loop_analysis.get_init_assignment(loop)
    end = loop_analysis.get_loop_end(loop)
    stride = loop_analysis.get_loop_stride(loop)
    if desc is None or read.subset is None or not loop.loop_variable:
        return True
    if start is None or end is None or stride in (None, 0):
        return True
    params = [str(loop.loop_variable)]
    rng = subsets.Range([(start, end, stride)])
    for st in region.states():
        for n in st.nodes():
            if not isinstance(n, nodes.AccessNode) or n.data != read.data:
                continue
            for e in st.in_edges(n):
                if e.data.is_empty():
                    continue
                written = e.data.get_dst_subset(e, st) or e.data.subset
                if written is None:
                    return True
                image = propagation.propagate_subset(
                    [Memlet(data=read.data, subset=written)], desc, params, rng, SymbolResolver().facts_at(st)
                )
                if (
                    subsets.intersects(read.subset, required(image.subset), SymbolResolver().facts_at(st))
                    is not dace.symbolic.Truth.FALSE
                ):
                    return True
    return False


def sinkable_prep(cb: ConditionalBlock, region: ControlFlowRegion, loop: LoopRegion) -> dict[str, str]:
    """The guard's condition prep, when the whole of it may ride into the loop body with the guard.

    ``_move`` relocates the guarded region only, so prep that sits on the PARENT loop's chain stays
    behind and keeps that loop at two blocks -- the shape a perfect-nest walk refuses. Taking the
    chain down is value-preserving when, for every assignment ``lhs = rhs`` on it: nothing outside
    the guard reads ``lhs`` (the loop's own bounds count as outside, being evaluated before the
    body runs), the moved body never redefines ``lhs``, ``rhs`` does not read the loop variable,
    and the body writes neither a name nor a location ``rhs`` reads. Then the value computed once
    before the loop and the value recomputed at the top of every iteration are the same value, and
    no reader loses its definition. All or nothing: a partial sink leaves a block behind and buys
    nothing.

    :param cb: The guard being pushed into ``loop``.
    :param region: ``cb``'s branch region -- the blocks that become the loop body.
    :param loop: The loop the guard is entering.
    :returns: The ``lhs -> rhs`` map to sink, empty when the chain cannot be taken as a whole.
    """
    parent = cb.parent_graph
    if not isinstance(parent, LoopRegion):
        return {}
    order = linear_blocks(parent, allow_assignments=True)
    if order is None or order[-1] is not cb or len(order) < 2:
        return {}
    if any(not isinstance(b, SDFGState) or b.number_of_nodes() != 0 for b in order[:-1]):
        return {}
    prep: dict[str, str] = {}
    for a, b in zip(order, order[1:], strict=False):
        prep.update(parent.edges_between(a, b)[0].data.assignments)
    if not prep:
        return {}
    lvar = str(loop.loop_variable)
    written = loop_analysis.written_names(region)
    bounds = loop_analysis.loop_header_names(loop)
    live = reads_outside(cb)
    arrays = cb.sdfg.arrays
    for lhs, rhs in prep.items():
        rfree = _free(rhs)
        if lhs in written or lhs in bounds or lhs in live or lhs in rfree:
            return {}
        if lvar in rfree or (rfree & written):
            return {}
        try:
            reads = memlets_in_ast(CodeBlock(rhs).code[0], arrays, include_scalars=True)
        except Exception:
            return {}
        if any(body_may_overwrite(region, loop, r) for r in reads):
            return {}
    return prep


def sinkable_loads(cb: ConditionalBlock, region: ControlFlowRegion, loop: LoopRegion) -> list[SDFGState]:
    """The states that load the guard's transient scalars ahead of ``cb``, when they may ride into the loop body.

    A guard's data operand is a scalar a load state sets before ``cb``, so the load stays on the parent loop's chain
    and keeps that loop at two blocks, as :func:`sinkable_prep` does for a symbol. The same premises let the chain
    follow the guard: only trap-free scalar loads (:func:`~dace.transformation.passes.canonicalize.guard_values.scalar_loads`),
    no assignment on the chain, nothing outside the guard reads the scalars, the moved body never writes them, the
    loads name no symbol the loop or the body binds, and the elements read are never written by the body. Then a load repeated at the top
    of every iteration yields the value the single load did. All or nothing.

    :param cb: The guard being pushed into ``loop``.
    :param region: ``cb``'s branch region -- the blocks that become the loop body.
    :param loop: The loop the guard is entering.
    :returns: The load states in chain order, empty when the chain cannot be taken as a whole.
    """
    parent = cb.parent_graph
    if not isinstance(parent, LoopRegion):
        return []
    order = linear_blocks(parent, allow_assignments=True)
    if order is None or order[-1] is not cb or len(order) < 2:
        return []
    loads = order[:-1]
    if any(not isinstance(b, SDFGState) for b in loads):
        return []
    if any(parent.edges_between(a, b)[0].data.assignments for a, b in zip(order, order[1:], strict=False)):
        return []
    sdfg = cb.sdfg
    names: OrderedSet[str] = OrderedSet()
    reads: list[tuple[str, Any]] = []
    for load in loads:
        found = scalar_loads(load, sdfg)
        if found is None:
            return []
        names |= found[0]
        reads += found[1]
    if not names:
        return []
    written = loop_analysis.written_names(region)
    bound = loop_analysis.assigned_symbols(region)
    inside = {id(block) for r in cb.all_control_flow_regions() for block in r.nodes()} | {id(load) for load in loads}
    if (
        names & (written | loop_analysis.loop_header_names(loop) | reads_outside(cb))
        or any(
            id(state) not in inside and not names.isdisjoint(node.data for node in state.data_nodes())
            for state in sdfg.states()
        )
        or any(subset is None for _, subset in reads)
        or any(bound & {str(sym) for sym in load.free_symbols} for load in loads)
    ):
        return []
    if any(body_may_overwrite(region, loop, Memlet(data=name, subset=subset)) for name, subset in reads):
        return []
    return loads


def splice_empty_prep_states(parent: ControlFlowRegion, block: ControlFlowBlock) -> None:
    """Drop the emptied boundary states that only forward into ``block``.

    :param parent: The region holding ``block``.
    :param block: The block whose empty predecessors are spliced out.
    """
    while any(
        isinstance(pred, SDFGState)
        and pred.number_of_nodes() == 0
        and parent.out_degree(pred) == 1
        and splice_empty_state(parent, pred, plain_edges_only=True)
        for pred in parent.predecessors(block)
    ):
        pass


def match_imperfect(
    cb: ConditionalBlock,
    use_index: dict[SDFG, tuple],
    payoff: bool = False,
    block_symbols: dict[ControlFlowBlock, set[str]] | None = None,
) -> tuple[ConditionalBlock, CodeBlock, ControlFlowRegion] | None:
    """Match ``cb`` as a guard over a *heterogeneous* body: a linear chain of ``LoopRegion`` and bare ``SDFGState``
    blocks with at least one of each (a frontend imperfect nest, e.g. ``if c: { for j: body1 ; s }``).

    Distinct from :func:`match_guard`, which only takes ``[prep..., one loop]``; here the guard is duplicated into
    every sibling (bare states first wrapped in a trivial single-iteration loop, so the duplicated guard sits *inside*
    that loop -- never a top-level ``ConditionalBlock``; the wrapper is spliced out later by
    ``TrivialLoopElimination``).
    The condition must be invariant w.r.t. every sibling loop and unclobbered by any sibling bare state. A region
    carrying an interstate-edge assignment or a state loading a transient scalar is a no-op (the assignment cannot be moved under the per-sibling guards, so
    it would run unconditionally) and a loud warning is emitted.

    :param cb: The conditional block to match.
    :param use_index: Per SDFG, its :func:`symbol_use_sites` and :func:`rebinding_loops`; filled on first need.
    :param block_symbols: The symbols of the blocks seen so far, see :func:`symbol_use_sites`.
    :returns: ``(cb, condition, region)`` or ``None``.
    """
    if len(cb.branches) != 1:
        return None
    cond, region = cb.branches[0]
    if cond is None or not isinstance(region, ControlFlowRegion):
        return None
    order = linear_blocks(region, allow_assignments=True)
    if order is None:
        return None
    if any(not isinstance(b, (LoopRegion, SDFGState)) for b in order):
        return None
    loops = [b for b in order if isinstance(b, LoopRegion)]
    states = [b for b in order if isinstance(b, SDFGState)]
    if not loops or not states:
        return None  # heterogeneous only; the pure cases are match_guard's job
    if payoff and not pays(cb, loops):
        return None
    # Leave the existing ``[prep states..., exactly one trailing loop]``
    # fast path entirely to match_guard (it places prep *inside* that loop).
    if len(loops) == 1 and order[-1] is loops[0] and all(isinstance(b, SDFGState) for b in order[:-1]):
        return None
    # A state that only loads a transient scalar is a symbol binding in disguise (data guards are scalars)
    if any(e.data.assignments for e in region.edges()) or any(
        st.number_of_nodes() and scalar_loads(st, cb.sdfg) is not None for st in states
    ):
        warnings.warn(
            "\n" + "!" * 78 + "\n"
            "MoveIfIntoLoop: refusing to distribute guard "
            f"{cond.as_string!r} over an imperfect nest in "
            f"{cb.label!r}: the branch carries an interstate-edge "
            "assignment or a scalar load that cannot be moved under the per-sibling "
            "guards and would execute UNCONDITIONALLY. Left unchanged.\n" + "!" * 78,
            stacklevel=2,
        )
        return None  # conservative: no inter-block interstate assignments
    # A scalar a bare state writes for a later sibling to read (a guard ``if_cond = ...``) keeps both under one guard:
    # guarded apart, the write no longer dominates the read, so the scalar cannot be private to an enclosing iteration.
    arrays = cb.sdfg.arrays
    read_later: set[str] = set()
    for block in reversed(order):
        reads, writes = block.read_and_write_sets()
        if isinstance(block, SDFGState) and any(
            arrays[n].transient and isinstance(arrays[n], data.Scalar) for n in writes & read_later
        ):
            return None
        read_later |= reads
    cfree = {str(s) for s in cond.get_free_symbols()}
    # The guard's truth must be the same for every sibling: it must not
    # depend on any sibling loop's variable / written data, nor on data a
    # sibling bare state writes.
    if any(str(lp.loop_variable) in cfree or (cfree & loop_analysis.written_names(lp)) for lp in loops):
        return None
    if any(cfree & _state_writes(st) for st in states):
        return None
    sdfg = cb.sdfg
    if sdfg not in use_index:
        use_index[sdfg] = (
            *loop_analysis.symbol_use_sites(sdfg, block_symbols),
            loop_analysis.rebinding_loops(sdfg),
        )
    if any(loop_analysis.counter_used_outside_loop(str(lp.loop_variable), lp, sdfg, *use_index[sdfg]) for lp in loops):
        return None
    return cb, cond, region


def _guarded_loop(loop: LoopRegion, cond: CodeBlock) -> LoopRegion:
    """Make the body of ``loop`` ``if cond: <original body>``; returns ``loop``."""
    body_blocks = list(loop.nodes())
    body_edges = list(loop.edges())
    body_start = loop.start_block
    inner = ControlFlowRegion(label=f"{loop.label}_g")
    for b in body_blocks:
        loop.remove_node(b)
    for b in body_blocks:
        inner.add_node(b, ensure_unique_name=True)
    for e in body_edges:
        inner.add_edge(e.src, e.dst, e.data)
    keep_start_block(inner, body_start)
    icb = ConditionalBlock(label=f"{loop.label}_if")
    icb.add_branch(CodeBlock(cond.as_string), inner)
    loop.add_node(icb, is_start_block=True, ensure_unique_name=True)
    return loop


def _trivial_guarded_loop(state: SDFGState, cond: CodeBlock) -> LoopRegion:
    """Wrap ``state`` in a trivial single-iteration loop whose body is
    ``if cond: <state>`` (the free-state perfect-nesting wrapper)."""
    inner = ControlFlowRegion(label=f"{state.label}_g")
    inner.add_node(state, is_start_block=True)
    icb = ConditionalBlock(label=f"{state.label}_if")
    icb.add_branch(CodeBlock(cond.as_string), inner)
    tv = f"__triv_{state.label}"
    triv = LoopRegion(f"{state.label}_triv", f"{tv} < 1", tv, f"{tv} = 0", f"{tv} = {tv} + 1")
    triv.add_node(icb, is_start_block=True)
    return triv


@properties.make_properties
@transformation.explicit_cf_compatible
class MoveIfIntoLoop(ppl.Pass):
    """Push a loop-invariant guarding conditional into the loop body (fixpoint).

    Handles both the ``[prep..., one loop]`` shape (the loop is hoisted to the
    conditional's position; its body becomes ``if c: { prep; body }``) and the
    heterogeneous imperfect-nest shape (each bare-state sibling is wrapped in a
    trivial single-iteration loop and a copy of the guard is pushed into every
    sibling loop). Both are value-preserving for a single-branch no-else guard
    with a sibling-invariant condition.
    """

    CATEGORY: str = "Canonicalization"

    payoff = properties.Property(
        dtype=bool,
        default=False,
        desc="Move a guard only where it can pay (:func:`pays`): canonicalization keeps a guard with no fusion partner whole",
    )

    def __init__(self, payoff: bool = False) -> None:
        super().__init__()
        self.payoff = payoff

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Repeatedly push guards into their loops until none remain.

        :param sdfg: The SDFG to transform in place.
        :returns: Number of guards moved, or ``None`` if none.
        """
        count = 0
        # A move hands blocks over whole and copies a loop it replaces: of the blocks that stay, only the states that
        # nest its SDFG use other symbols afterwards
        block_symbols: dict[ControlFlowBlock, set[str]] = {}

        def forget_nesting_states(moved_in: SDFG) -> None:
            nested = moved_in
            while nested.parent is not None:
                block_symbols.pop(nested.parent, None)
                nested = nested.parent_sdfg

        # One sweep per round: a move keeps every block alive, so the rest of the snapshot stays valid and a guard
        # the move stacked on another is reached by the next sweep.
        while True:
            guards = [r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, ConditionalBlock)]
            moved = 0
            for cb in guards:
                m = match_guard(cb, self.payoff, block_symbols)
                if m is not None:
                    forget_nesting_states(cb.sdfg)
                    self._move(*m)
                    moved += 1
            if not moved:
                # A move hoists the loops whole and adds no use of their counters, so one index serves the sweep
                use_index: dict[SDFG, tuple] = {}
                for cb in guards:
                    m = match_imperfect(cb, use_index, self.payoff, block_symbols)
                    if m is not None:
                        forget_nesting_states(cb.sdfg)
                        self._move_imperfect(*m)
                        moved += 1
            if not moved:
                return count or None
            count += moved

    @staticmethod
    def push(cb: ConditionalBlock) -> bool:
        """Push the guard ``cb`` into the loop its branch ends in.

        :param cb: The guard to push.
        :returns: Whether it moved; if not, the graph is unchanged.
        """
        m = match_guard(cb)
        if m is not None:
            MoveIfIntoLoop._move(*m)
        return m is not None

    @staticmethod
    def _move(cb: ConditionalBlock, cond: CodeBlock, region: ControlFlowRegion):
        """Hoist the loop to ``cb``'s position; the new loop body is
        ``if cond: { prep ; original-loop-body }`` with all condition-prep
        states and their interstate-edge assignments preserved."""
        parent = cb.parent_graph
        in_edges = list(parent.in_edges(cb))
        out_edges = list(parent.out_edges(cb))
        is_start = parent.start_block is cb
        moved_loop = required(linear_blocks(region, allow_assignments=True))[-1]
        sunk = sinkable_prep(cb, region, moved_loop)
        loads = sinkable_loads(cb, region, moved_loop)

        # Splice the loop's body in place of the loop so the region becomes  prep... -> body...
        # ``cb`` is dropped below, so its branch region is rewritten in place rather than copied.
        rc = region
        order = linear_blocks(rc, allow_assignments=True)
        loop_c = required(order)[-1]
        edge_into_loop = next((e for e in rc.edges() if e.dst is loop_c), None)

        lb_blocks = list(loop_c.nodes())
        lb_start = loop_c.start_block
        lb_edges = list(loop_c.edges())
        for b in lb_blocks:
            loop_c.remove_node(b)
        rc.remove_node(loop_c)
        for b in lb_blocks:
            rc.add_node(b, ensure_unique_name=True)
        for e in lb_edges:
            rc.add_edge(e.src, e.dst, copy.deepcopy(e.data))
        if edge_into_loop is not None:
            rc.add_edge(edge_into_loop.src, lb_start, copy.deepcopy(edge_into_loop.data))
            keep_start_block(rc, required(order)[0])
        else:
            keep_start_block(rc, lb_start)

        inner_cb = ConditionalBlock(label=f"{loop_c.label}_if")
        inner_cb.add_branch(CodeBlock(cond.as_string), rc)

        new_loop = copy.deepcopy(loop_c)
        for b in list(new_loop.nodes()):
            new_loop.remove_node(b)
        new_loop.add_node(inner_cb, is_start_block=True, ensure_unique_name=True)
        if sunk:
            new_loop.add_state_before(inner_cb, f"{new_loop.label}_prep", is_start_block=True, assignments=dict(sunk))
        for load in loads:
            sunk_load = new_loop.add_state_before(
                inner_cb, f"{new_loop.label}_load", is_start_block=not new_loop.in_degree(inner_cb)
            )
            for node in load.nodes():
                sunk_load.add_node(node)
            for edge in load.edges():
                sunk_load.add_edge(edge.src, edge.src_conn, edge.dst, edge.dst_conn, edge.data)
            for node in list(load.nodes()):
                load.remove_node(node)

        parent.add_node(new_loop, ensure_unique_name=True)
        for e in in_edges:
            parent.add_edge(e.src, new_loop, copy.deepcopy(e.data))
        for e in out_edges:
            parent.add_edge(new_loop, e.dst, copy.deepcopy(e.data))
        for e in in_edges + out_edges:
            parent.remove_edge(e)
        parent.remove_node(cb)
        if is_start:
            keep_start_block(parent, new_loop)
        if loads:
            splice_empty_prep_states(parent, new_loop)
        if sunk:
            # ``sinkable_prep`` vetted the whole parent chain, so every edge left here carries
            # prep that now lives in the loop body; stripped, the chain's states splice away.
            for e in parent.edges():
                for lhs in sunk:
                    e.data.assignments.pop(lhs, None)
            splice_empty_prep_states(parent, new_loop)

    @staticmethod
    def _move_imperfect(cb: ConditionalBlock, cond: CodeBlock, region: ControlFlowRegion):
        """Replace ``cb`` with the branch body's blocks in order, each carrying
        its own copy of the guard: a sibling ``LoopRegion`` becomes a loop
        whose body is ``if cond: <body>``; a bare ``SDFGState`` becomes a
        trivial single-iteration loop whose body is ``if cond: <state>``."""
        parent = cb.parent_graph
        in_edges = list(parent.in_edges(cb))
        out_edges = list(parent.out_edges(cb))
        is_start = parent.start_block is cb

        # ``cb`` is dropped below, so its branch hands its blocks over.
        order = required(linear_blocks(region, allow_assignments=True))
        # While each block hangs in the tree: a loop out of it lists its new regions by a whole-tree reset
        units = [
            (_guarded_loop(b, cond) if isinstance(b, LoopRegion) else _trivial_guarded_loop(b, cond)) for b in order
        ]
        for b in order:
            region.remove_node(b)

        for u in units:
            parent.add_node(u, ensure_unique_name=True)
        for a, b in zip(units, units[1:]):
            parent.add_edge(a, b, InterstateEdge())
        for e in in_edges:
            parent.add_edge(e.src, units[0], copy.deepcopy(e.data))
        for e in out_edges:
            parent.add_edge(units[-1], e.dst, copy.deepcopy(e.data))
        for e in in_edges + out_edges:
            parent.remove_edge(e)
        parent.remove_node(cb)
        if is_start:
            keep_start_block(parent, units[0])
