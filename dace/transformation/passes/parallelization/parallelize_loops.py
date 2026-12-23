# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Lift every parallelizable loop of an SDFG to a Map, outermost-first."""

import contextlib
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, NamedTuple

from ordered_set import OrderedSet

from dace import properties, subsets, symbolic
from dace.memlet import Memlet
from dace.sdfg import SDFG, nodes
from dace.sdfg.analysis import cfg as cfg_analysis
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.propagation import propagate_memlets_sdfg, propagate_memlets_state
from dace.sdfg.sdfg import forget_facts, memoize_facts
from dace.sdfg.state import ControlFlowRegion, LoopRegion, SDFGState, SymbolResolver
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.dataflow.wcr_conversion import AugAssignToWCR, WCRToAugAssign
from dace.transformation.interstate.loop_to_map import (
    UNCOMPUTED,
    LiftContext,
    LiftInvariants,
    LoopFacts,
    LoopLift,
    LoopRefusal,
    Refusal,
    build_lift_context,
    build_lift_invariants,
    index_block_symbols,
    index_flow_region,
    last_iteration,
    spans_small_symbols,
    unindex_flow_region,
)
from dace.transformation.passes.analysis import array_facts, canon_stats, loop_analysis
from dace.transformation.passes.analysis.loop_analysis import enclosing_loops
from dace.transformation.passes.canonicalize.normalization.normalize_wcr import NormalizeWCR


class Verdict(NamedTuple):
    """What one probe of a loop answered: whether it lifts, and why not (``None`` when it lifts or the probe
    names no reason)."""

    accepted: bool
    refusal: LoopRefusal | None


class ProbeSession:
    """What the loop probes of one analysis share while the graph stands: one symbol resolver, per SDFG the lift
    invariants and context (:class:`LiftContext`), and the verdicts already asked. The plain verdict of a loop the
    :class:`ParallelizeLoops` record (:data:`REFUSALS`) holds is the record's. Valid until the graph changes: a pass
    that changes an SDFG calls :meth:`forget` on it before probing it again."""

    def __init__(self, refusals: dict[LoopRegion, LoopRefusal | None] | None = None) -> None:
        self.resolver = SymbolResolver()
        self.invariants: dict[SDFG, LiftInvariants] = {}
        self.contexts: dict[SDFG, LiftContext] = {}
        self.loop_facts: dict[LoopRegion, LoopFacts] = {}
        # A copy: forgetting drops the entries of changed loops without touching the sweep's own record
        self.refusals = None if refusals is None else dict(refusals)
        self.verdicts: dict[tuple[LoopRegion, frozenset[str], frozenset[str], frozenset[str], bool], Verdict] = {}

    def bind(self, xform: LoopLift, sdfg: SDFG) -> LoopLift:
        """``xform`` set up to probe the loops of ``sdfg`` with what this session holds."""
        inv = self.invariants.get(sdfg)
        if inv is None:
            inv = self.invariants[sdfg] = build_lift_invariants(sdfg)
        ctx = self.contexts.get(sdfg)
        if ctx is None:
            ctx = self.contexts[sdfg] = build_lift_context(sdfg, inv, self.loop_facts)
        xform.lift_context = ctx
        xform.symbol_resolver = self.resolver
        return xform

    def verdict(
        self,
        loop: LoopRegion,
        arrays: frozenset[str] = frozenset(),
        reads: frozenset[str] = frozenset(),
        private: frozenset[str] = frozenset(),
        ignore_pin: bool = False,
    ) -> Verdict:
        """Whether ``loop`` lifts with the conflicts of ``arrays`` waived (:attr:`LoopLift.contract_arrays`), the
        reads of ``reads`` waived (:attr:`LoopLift.contract_reads`) and ``private`` made iteration-private
        (:attr:`LoopLift.assume_private`), probed once per loop and waiver while the graph stands. The plain verdict
        (nothing waived) of a loop in the record is the record's: a ``None`` entry is a loop accepted and held
        back. ``ignore_pin``
        asks for the verdict as if ``loop`` were not pinned."""
        key = (loop, arrays, reads, private, ignore_pin)
        found = self.verdicts.get(key)
        if found is not None:
            return found
        if not (arrays or reads or private or ignore_pin) and self.refusals is not None and loop in self.refusals:
            refusal = self.refusals[loop]
            found = Verdict(refusal is None, refusal)
        else:
            xform = LoopLift()
            xform.contract_arrays, xform.contract_reads = arrays, reads
            accepted = loop_parallelizes(loop, xform, private, session=self, ignore_pin=ignore_pin)
            found = Verdict(accepted, None if accepted else xform.last_refusal)
        self.verdicts[key] = found
        return found

    def lifts_once_private(self, loop: LoopRegion, private: frozenset[str]) -> bool:
        """Whether ``loop``, refused as it stands on one of the ``private`` containers, lifts once they are
        iteration-private. A refusal on another container, or for structure, bounds or symbols, survives the
        privatization unchanged, so it is not probed again."""
        verdict = self.verdict(loop)
        if verdict.accepted or verdict.refusal is None or verdict.refusal.container not in private:
            return False
        return self.verdict(loop, private=private).accepted

    def forget(self, sdfg: SDFG) -> None:
        """Drop what this session derived for ``sdfg``, the SDFGs nested in it and the SDFGs around it, after a change
        to ``sdfg``: the loops around hold the changed one, so their body facts, contexts and verdicts describe the old
        body."""
        within = OrderedSet(sdfg.all_sdfgs_recursive())
        around = OrderedSet()
        owner = sdfg.parent_sdfg
        while owner is not None:
            around.add(owner)
            owner = owner.parent_sdfg
        touched = within | around
        for changed in touched:
            self.invariants.pop(changed, None)
            self.contexts.pop(changed, None)
        for loop in [loop for loop in self.loop_facts if loop.sdfg in touched]:
            del self.loop_facts[loop]
        for key in [key for key in self.verdicts if key[0].sdfg in touched]:
            del self.verdicts[key]
        if self.refusals is not None:
            for loop in [loop for loop in self.refusals if loop.sdfg in touched]:
                del self.refusals[loop]
        self.resolver.forget_within(sdfg)


#: The ``pipeline_results`` key under which the passes after :class:`ParallelizeLoops` leave their
#: :class:`ProbeSession` for the next one: a pass that changes an SDFG forgets it there, so it stands for the graph as
#: it is.
PROBES = "ParallelizeLoops.probes"


def probes_of(pipeline_results: dict[str, Any]) -> ProbeSession:
    """The :class:`ProbeSession` of ``pipeline_results``, started from the :data:`REFUSALS` a :class:`ParallelizeLoops`
    sweep left on this graph, if any."""
    if PROBES not in pipeline_results:
        pipeline_results[PROBES] = ProbeSession(pipeline_results.get(REFUSALS))
    return pipeline_results[PROBES]


#: The ``pipeline_results`` key under which :class:`ParallelizeLoops` leaves ``{loop: LoopRefusal}`` for every loop it
#: probed and kept a loop, in probe order; the passes after it in a pipeline act on these loops only.
REFUSALS = "ParallelizeLoops.refusals"

#: Added to the hint of a map whose stores were proven disjoint through array facts.
FACTS_NOTE = "stores proven disjoint by array facts: {facts}"


def candidate_loops(region: ControlFlowRegion) -> list[LoopRegion]:
    """Every loop in ``region``, itself included, and its nested SDFGs that carries an iteration variable."""
    return [r for r in region.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion) and r.loop_variable]


def edge_assignment_counts(region: ControlFlowRegion) -> Counter[str]:
    """How many interstate edges of ``region`` and its sub-regions (not across nested SDFGs) assign each name."""
    return Counter(k for e in region.all_interstate_edges() for k in e.data.assignments)


@dataclass(slots=True)
class LiftSite:
    """What a lift is about to change, read off the graph just before ``LoopLift.rewrite``: the loop's
    region is the only one whose own blocks and edges change, and the loop's subtree moves as a whole."""

    #: the region's own blocks, in block order
    level_order: list[Any]
    #: the loop's own entry plus every block of its subtree in the SDFG's block order
    subtree_size: int
    loop_states: OrderedSet
    region_edges: Counter
    loop_edges: Counter
    inner_loops: list[LoopRegion]
    #: the loop and every region within it (not across nested SDFGs)
    loop_regions: list[Any]

    @staticmethod
    def capture(loop: LoopRegion) -> "LiftSite":
        region = loop.parent_graph
        return LiftSite(
            level_order=list(cfg_analysis.blockorder_topological_sort(region, recursive=False)),
            subtree_size=1 + sum(1 for _ in cfg_analysis.blockorder_topological_sort(loop)),
            loop_states=OrderedSet(loop.states()),
            region_edges=Counter(k for e in region.edges() for k in e.data.assignments),
            loop_edges=edge_assignment_counts(loop),
            inner_loops=[r for r in candidate_loops(loop) if r is not loop],
            loop_regions=list(loop.all_control_flow_regions()),
        )


def lifted_blocks(site: LiftSite, loop: LoopRegion, region: ControlFlowRegion) -> list[SDFGState] | None:
    """The blocks the lift put in ``loop``'s place, if the region's block order is the old one with the loop
    replaced by them -- the one case in which the SDFG's block order can be patched instead of rebuilt."""
    level_after = list(cfg_analysis.blockorder_topological_sort(region, recursive=False))
    before = {id(b) for b in site.level_order}
    added = [b for b in level_after if id(b) not in before]
    if not added or not all(isinstance(b, SDFGState) for b in added):
        return None
    k = next(i for i, b in enumerate(site.level_order) if b is loop)
    expected = site.level_order[:k] + added + site.level_order[k + 1 :]
    if len(expected) != len(level_after) or any(a is not b for a, b in zip(expected, level_after)):
        return None
    return added


def patch_context(
    ctx: LiftContext, sd: SDFG, loop: LoopRegion, region: ControlFlowRegion, site: LiftSite, added: list[SDFGState]
) -> bool:
    """Bring ``sd``'s context up to date after ``loop`` was lifted, instead of rebuilding it from the whole SDFG.

    Every field is what :func:`build_lift_context` would compute now: the loop's subtree leaves the
    block order and the access index, the added states take its place, and the free symbols are the ones
    the lift handed over (or walked again, when it had none).

    :returns: ``False`` if the context cannot be patched and must be rebuilt.
    """
    start = ctx.block_index.get(loop)
    if start is None:
        return False
    ctx.block_order = ctx.block_order[:start] + added + ctx.block_order[start + site.subtree_size :]
    ctx.block_index = {block: i for i, block in enumerate(ctx.block_order)}
    for state in site.loop_states:
        for node in state.data_nodes():
            holders = ctx.access_states.get(node.data)
            if holders is not None:
                holders.discard(state)
    for state in added:
        for node in state.data_nodes():
            ctx.access_states[node.data].add(state)
    fresh = ctx.post_lift_free_symbols
    ctx.sdfg_free_symbols = set(sd.free_symbols) if fresh is None else fresh
    ctx.post_lift_free_symbols = None
    ctx.internalized_data = None
    if ctx.edge_assignments is not None:
        after = Counter(k for e in region.edges() for k in e.data.assignments)
        ctx.edge_assignments = ctx.edge_assignments - (site.region_edges + site.loop_edges) + after
    if ctx.symbol_uses is not None:
        for state in added:
            index_block_symbols(ctx, state)
    if ctx.flow_readers is not None:
        for gone in site.loop_regions:
            unindex_flow_region(ctx, gone)
        unindex_flow_region(ctx, region)
        index_flow_region(ctx, region)
    return True


def loop_order_key(loop: LoopRegion) -> tuple[int, int]:
    """Sort key placing OUTERMOST loops first: nested-SDFG level, then control-flow nesting depth."""
    sdfg_level = 0
    sd = loop.sdfg
    while sd is not None and sd.parent_sdfg is not None:
        sdfg_level += 1
        sd = sd.parent_sdfg

    depth = 0
    graph = loop.parent_graph
    while graph is not None and not isinstance(graph, SDFG):
        depth += 1
        graph = graph.parent_graph
    return (sdfg_level, depth)


@properties.make_properties
@transformation.explicit_cf_compatible
class ParallelizeLoops(ppl.Pass):
    """Lift every loop ``LoopToMap`` accepts into a Map, top-down, once per level; one refused on a scratch buffer lifts
    with the buffer expanded by one iteration-indexed dimension.

    A loop refused on in-place updates (``a[f(i)] += v``) has two parallel forms, and the cheaper one is taken: a plain
    map behind a run-time check that keeps the updates apart, when a premise gives one (:meth:`version_updates`), else a
    map that reduces with atomics or private copies. ``a[i * inc] += b[i]`` is 7 to 10 times slower as the second on
    one thread.

    Each SDFG's loops are probed once, outermost first; a lifted loop's body becomes a nested SDFG, which the next
    level sweeps with the SDFGs already nested in maps. Outermost first because deepest-first lifts an inner loop
    into a nested SDFG whose outer memlet propagates wider, and the enclosing loop then fails ``LoopToMap``'s
    ``a*i+b`` write check. Every ``apply`` follows a full probe of the loop against the current graph; the one
    exception is :func:`parallelize_loop` with ``proven=True``, for a caller whose own proof replaces the probe.

    The probes of one SDFG share its :class:`LiftContext` (types, access index, block order), patched after each
    lift. Memlets are propagated once, at the end. Code that lifts ONE given loop calls :func:`parallelize_loop`;
    code that asks whether a loop would lift calls :func:`loop_parallelizes`.
    """

    CATEGORY: str = "Optimization Preparation"

    permissive = properties.Property(
        dtype=bool, default=False, desc="Probe loops in permissive mode, skipping the conservative refusals."
    )
    propagate = properties.Property(
        dtype=bool,
        default=True,
        desc="Propagate memlets over the whole SDFG once, after the last lift. "
        "Set False only if the caller propagates itself.",
    )

    def __init__(self, permissive: bool = False, propagate: bool = True):
        self.permissive = permissive
        self.propagate = propagate

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Lift the loops that map as they stand, version those refused on updates, then reduce the updates left.

        :returns: The number of loops lifted or versioned, or ``None`` if none were.
        """
        # LoopToMap and propagation re-parse bounds from strings; parse every name at the dtype some
        # SDFG of the tree declares, as canonicalize does, or a bound and a shape stop cancelling. An
        # enclosing authority (canonicalize's) already does, and keeps what a lift declares.
        scope = contextlib.nullcontext()
        if not symbolic.symbol_dtype_authority_active():
            scope = symbolic.serialization_symbol_dtypes(
                {name: dtype for nested in sdfg.all_sdfgs_recursive() for name, dtype in nested.symbols.items()}
            )
        with scope:
            applied = self.lift_all(sdfg, pipeline_results)
            refusals = pipeline_results[REFUSALS]
            updating = [loop for loop, refusal in refusals.items() if refused_on_updates(loop, refusal)]
            if updating:
                session = ProbeSession(refusals)
                versioned = self.version_updates(sdfg, session)
                # Each sweep probes every loop left, so none runs for updates that no reduction rescues
                if versioned or any(rescuing_reductions(loop, session, refusals[loop]) for loop in updating):
                    applied += versioned + self.lift_all(sdfg, pipeline_results, reduce_updates=True)
            if applied:
                finish(sdfg, self.propagate)
        return applied or None

    @staticmethod
    def version_updates(sdfg: SDFG, session: ProbeSession) -> int:
        """Version the nests that hold a loop refused on updates under the premises that make them maps with no
        reduction: segments that do not overlap, distinct columns, a nonzero stride or a carried distance. The outermost
        loop a premise covers is versioned, whatever it was refused on itself. :returns: how many were versioned."""
        # avoid an import cycle (the versioning passes lift through this module)
        from dace.transformation.passes.parallelization.contracts.versioning import (
            VersionUnderColumnPremises,
            VersionUnderConstraintPremises,
            VersionUnderDisjointPremises,
        )

        def updates(loop: LoopRegion) -> bool:
            return any(refused_on_updates(inner, session.verdict(inner).refusal) for inner in candidate_loops(loop))

        versioned = 0
        for premise in (VersionUnderDisjointPremises(), VersionUnderColumnPremises(), VersionUnderConstraintPremises()):
            with canon_stats.nested_unit(sdfg, premise):
                versioned += premise.version(sdfg, session, among=updates)
        return versioned

    def lift_all(self, sdfg: SDFG, pipeline_results: dict[str, Any], reduce_updates: bool = False) -> int:
        """Lift every liftable loop, top-down: the loops of each SDFG once, outermost first, then the SDFGs nested in
        it, which hold the bodies of its lifted loops; memlets are propagated once, at the end. With
        ``reduce_updates``, a loop refused on its updates lifts with them as reductions.

        :returns: The number of loops lifted.
        """
        pipeline_results[REFUSALS] = {}
        applied = 0
        # Two lifetimes. The invariants are what a lift cannot change -- the symbol/array types, the
        # StructureView flag, and every block's free symbols -- so they are built once per SDFG and
        # never rebuilt. The contexts hold what a lift does change (the access-node index, the block
        # order, the cfg ids) and are patched or dropped after every lift.
        invariants: dict[SDFG, LiftInvariants] = {}
        contexts: dict[SDFG, LiftContext] = {}
        # loop -> the facts derived from its own body. Only a lift INSIDE a loop invalidates them.
        loop_facts: dict[Any, LoopFacts] = {}
        # Every probe reads the facts of its loop's SDFG and of each SDFG nesting it; only a lift changes them,
        # and ``lift`` drops the lifted SDFG's.
        with memoize_facts(sdfg):
            # One instance, reused: setting ``loop`` and probing overwrites every field a probe reads.
            xform = LoopLift()
            xform.symbol_resolver = SymbolResolver()
            # The states of the maps lifted, propagated once the sweeps end
            unpropagated: list[SDFGState] = []
            level = [sdfg]
            while level:
                deeper: list[SDFG] = []
                for sd in level:
                    applied += self.sweep(
                        sd, xform, pipeline_results, contexts, invariants, loop_facts, unpropagated, reduce_updates
                    )
                    deeper += [
                        node.sdfg
                        for state in sd.states()
                        for node in state.nodes()
                        if isinstance(node, nodes.NestedSDFG) and node.sdfg
                    ]
                level = deeper
            if not self.propagate:
                propagate_lifted(unpropagated, xform.symbol_resolver)
        return applied

    def sweep(
        self,
        sd: SDFG,
        xform: LoopLift,
        pipeline_results: dict[str, Any],
        contexts: dict[SDFG, LiftContext],
        invariants: dict[SDFG, LiftInvariants],
        loop_facts: dict[Any, LoopFacts],
        unpropagated: list[SDFGState] | None = None,
        reduce_updates: bool = False,
    ) -> int:
        """Probe each loop of ``sd`` once, outermost first, and lift the accepted ones; a lifted loop's inner loops
        move with its body into a nested SDFG, which the next level sweeps. A loop refused on an access of an inner
        loop lifted after it is probed once more.

        :param contexts: per-SDFG :class:`LiftContext` cache; a lift patches or drops the lifted SDFG's entry.
        :param invariants: per-SDFG facts a lift cannot change; built on first use, never rebuilt.
        :param loop_facts: per-loop body facts; dropped for the ancestors of each lift.
        :param unpropagated: collects the states of the lifted maps for the caller to propagate (see :meth:`lift`).
        :param reduce_updates: lift a loop refused on its updates with them as reductions.
        :returns: the number of loops lifted.
        """
        refusals: dict[LoopRegion, LoopRefusal | None] = pipeline_results[REFUSALS]
        # ``sd``'s free symbols as of the end of the last lift in it, handed over by ``apply`` rather than walked again
        # by the next ``build_lift_context``
        fresh_free_symbols = None
        loops = [r for r in sd.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable]

        def visit(loop: LoopRegion) -> bool:
            """Probe ``loop`` and lift it if accepted; whether it was lifted."""
            nonlocal fresh_free_symbols
            # Moved into the body of an enclosing loop lifted before it: the next level probes it there
            if loop.sdfg is not sd:
                return False
            graph = loop.parent_graph
            inv = invariants.get(sd)
            if inv is None:
                inv = invariants[sd] = build_lift_invariants(sd)
            ctx = contexts.get(sd)
            if ctx is None:
                ctx = contexts[sd] = build_lift_context(sd, inv, loop_facts, fresh_free_symbols)
                fresh_free_symbols = None
            xform.lift_context = ctx
            # Read before ``lift``, which applies: a lift that edits this mapping moves the parent's free symbols.
            pnode = sd.parent_nsdfg_node
            mapping_keys = None if pnode is None else tuple(pnode.symbol_mapping.keys())
            sites: list[LiftSite] = []
            if not lift(
                xform,
                loop,
                before_apply=lambda: sites.append(LiftSite.capture(loop)),
                unpropagated=unpropagated,
                permissive=self.permissive,
                expand_buffers=True,
                reduce_updates=reduce_updates,
            ):
                # ``None``: accepted, then held back (a SMALL range under a proof)
                refusals[loop] = xform.last_refusal
                return False
            refusals.pop(loop, None)
            site = sites[0]
            added = lifted_blocks(site, loop, graph)
            # Only ``sd``'s context is stale. A lift rewrites ``sd``'s own graph and builds a new nested SDFG; the one
            # thing it touches outside is the ``symbol_mapping`` of the node nesting ``sd``, which only the parent's
            # free symbols read. The lifted SDFG's context is patched in place when its region's block order allows
            # it; every enclosing SDFG's context loses the iterator from the loops it counts.
            # A rescue that turned updates into WCR rewrote the body under ``ctx`` and dropped it from ``xform``
            if xform.lift_context is not ctx or added is None or not patch_context(ctx, sd, loop, graph, site, added):
                del contexts[sd]
                fresh_free_symbols = ctx.post_lift_free_symbols
            if mapping_keys is not None and mapping_keys != tuple(pnode.symbol_mapping.keys()):
                contexts.pop(sd.parent_sdfg, None)
            owner = sd
            while owner is not None:
                kept = contexts.get(owner)
                if kept is not None and kept.loop_variables is not None:
                    kept.loop_variables = kept.loop_variables - Counter({loop.loop_variable: 1})
                owner = owner.parent_sdfg
            loop_facts.pop(loop, None)
            # An enclosing region's read/write sets are PATCHED, not dropped: a lift adds no access, and the only
            # names that leave are the body-local containers it internalized. The region's block order and its
            # loop-local-transient analysis genuinely change under it.
            gone = ctx.internalized_data
            region = graph
            while region is not None and not isinstance(region, SDFG):
                facts = loop_facts.get(region)
                if facts is not None:
                    if gone and facts.read_write is not UNCOMPUTED:
                        read_set, write_set = facts.read_write
                        facts.read_write = (read_set - gone, write_set - gone)
                    facts.block_order = UNCOMPUTED
                    facts.carried = UNCOMPUTED
                region = region.parent_graph
            return True

        order = sorted(loops, key=loop_order_key)
        # loop -> the iteration variables of the loops lifted inside it
        lifted_inside: dict[LoopRegion, set[str]] = {}

        def lift_and_note(loop: LoopRegion) -> int:
            enclosing = enclosing_loops(loop)
            if not visit(loop):
                return 0
            for outer in enclosing:
                lifted_inside.setdefault(outer, set()).add(loop.loop_variable)
            return 1

        applied = sum(lift_and_note(loop) for loop in order)
        # A loop refused on an access of an inner loop lifted since sees that access as the range the lift
        # propagated: probed once more, innermost first, so a chain of such loops lifts bottom-up.
        for loop in reversed(order):
            refusal = refusals.get(loop) if loop.sdfg is sd else None
            if refusal is not None and names_any(refusal, lifted_inside.get(loop, set())):
                if unpropagated:
                    propagate_lifted(unpropagated, xform.symbol_resolver, within=sd)
                applied += lift_and_note(loop)
        return applied


def parallelize_loop(
    sdfg: SDFG,
    loop: LoopRegion,
    proven: bool = False,
    contract_arrays: frozenset[str] = frozenset(),
    contract_reads: frozenset[str] = frozenset(),
    propagate: bool = True,
    expand_buffers: bool = False,
) -> bool:
    """Lift ONE loop the way :class:`ParallelizeLoops` lifts each candidate, then run its post-lift steps.

    :param sdfg: the SDFG to prune and propagate after the lift; it must contain ``loop``.
    :param loop: the loop to lift, in ``sdfg`` or one of its nested SDFGs.
    :param proven: skip the ``LoopToMap`` probe. Only for a caller holding an independence proof
                   the probe cannot reconstruct: a wavefront legality proof, or a runtime guard
                   that rules out colliding writes. A loop over ``SMALL`` symbols still stays a loop.
    :param contract_arrays: containers whose write conflicts the caller has proven absent; the dependence
                            test still checks every other container.
    :param contract_reads: containers whose reads the caller has proven clear of other iterations' writes.
    :param propagate: propagate the memlets of ``sdfg`` after the lift (else the caller propagates).
    :param expand_buffers: lift ``loop`` also when an iteration-private expansion of its scratch buffers rescues it.
    :returns: whether ``loop`` was lifted.
    """
    xform = LoopLift()
    xform.contract_arrays = contract_arrays
    xform.contract_reads = contract_reads
    if not lift(xform, loop, proven, expand_buffers=expand_buffers):
        return False
    finish(sdfg, propagate)
    return True


def lift(
    xform: LoopLift,
    loop: LoopRegion,
    proven: bool = False,
    before_apply: Callable[[], None] | None = None,
    unpropagated: list[SDFGState] | None = None,
    permissive: bool = False,
    expand_buffers: bool = False,
    reduce_updates: bool = False,
) -> bool:
    """Probe ``loop`` against the CURRENT graph and lift it if ``LoopToMap`` accepts it.

    :param xform: the instance to match; its ``lift_context``, when set, supplies the shared analysis.
    :param proven: skip the probe, see :meth:`parallelize_loop`.
    :param before_apply: called once the probe accepted, just before the graph changes.
    :param unpropagated: where to leave the states of the lifted map for the caller to propagate; ``None``
                         propagates them here.
    :param permissive: probe in permissive mode, skipping the conservative refusals.
    :param expand_buffers: lift a refused loop that an iteration-private expansion of its scratch buffers rescues.
    :param reduce_updates: lift a refused loop that turning its in-place updates into WCR rescues.
    :returns: whether ``loop`` was lifted.
    """
    sd = loop.sdfg
    xform.loop = loop
    facts: list[array_facts.Fact] = []
    vouched: list[str] = []
    expanded: list[str] | None = None
    reduced = False
    if not proven and not probe(xform, loop, facts, vouched, permissive):
        expanded = rescuing_buffers(xform, loop, facts, permissive) if expand_buffers else None
        reduced = reduce_updates and expanded is None and reduce_accumulations(xform, loop, facts, vouched, permissive)
        if expanded is None and not reduced:
            return False
    if expanded:
        # avoid an import cycle
        from dace.transformation.passes.buffer_expansion import expand_iteration_private

        expand_iteration_private(sd, loop, expanded)
        # The expansion rewrote the loop's subsets and the buffers' shapes: what was derived from them is stale.
        if xform.lift_context is not None:
            xform.lift_context.loop_facts.pop(loop, None)
            xform.lift_context.extent_types = None
        if xform.symbol_resolver is not None:
            xform.symbol_resolver.forget_within(sd)
    # A proof of independence replaces the dependence test, not the scale rule: a SMALL loop stays sequential.
    if proven and xform.keep_small_loops_sequential and spans_small_symbols(loop):
        return False
    if before_apply is not None:
        before_apply()
    end, last = loop_analysis.get_loop_end(loop), last_iteration(loop)
    # The lifted states are propagated below, whole: the rewrite need not propagate each memlet it routes.
    propagate_edges, xform.propagate_edges = xform.propagate_edges, False
    try:
        with memoize_facts(loop, active=False):
            xform.rewrite()
    finally:
        xform.propagate_edges = propagate_edges
    # The lift edits ``sd``'s descriptors, symbols and interstate edges, and builds a new nested SDFG. The one
    # edit outside ``sd``, the symbol mapping of the node nesting it, is not a fact of its parent.
    forget_facts(sd)
    # So the probes' resolver, once it forgets ``sd`` and what is nested in it, still holds what every enclosing
    # SDFG resolved, and the propagation below need not derive their facts again.
    resolver = xform.symbol_resolver
    if resolver is not None:
        resolver.forget_within(sd)
    node, state = xform.lifted_entry, xform.lifted_state
    rb, re_, rs = node.map.range[0]
    if last is not None and last != end and re_ == end:
        # LoopToMap ends the map at the loop bound; a strided map ends at its last iterate, or the memlets
        # propagated over it reach past the array (s351: ``range(0, 4 * N, 4)`` reading ``b[i + 3]``).
        node.map.range = subsets.Range([(rb, last, rs)])
    if facts:
        note = FACTS_NOTE.format(facts="; ".join(array_facts.describe(array, fact) for array, fact in facts))
        node.specialization_hint = "\n".join(h for h in (node.specialization_hint, note) if h)
    # LoopToMap connects the body's nested SDFG through whole arrays; its per-iteration accesses
    # (``T[k]``) are what lets a later fusion see one element per iteration. Only this state, so the
    # cost stays independent of ``propagate``; in a sweep, once it ends.
    # Updates converted to WCR move onto the map boundary, which reads the propagated memlets: this state now.
    if unpropagated is None or reduced:
        propagate_memlets_state(sd, state, resolver)
        if reduced:
            reduce_at_boundary(state, node)
    else:
        unpropagated.append(state)
    return True


def rescuing_buffers(
    xform: LoopLift, loop: LoopRegion, facts: list[array_facts.Fact], permissive: bool = False
) -> list[str] | None:
    """After :func:`probe` refused ``loop``: the buffers whose expansion makes the probe accept it, each one a
    refusal named and :func:`~dace.transformation.passes.buffer_expansion.rescues` admits; ``None`` if there are none.
    Changes nothing."""
    # avoid an import cycle
    from dace.transformation.passes import buffer_expansion

    assumed = xform.assume_private
    buffers: list[str] = []
    try:
        while True:
            refusal = xform.last_refusal
            name = None if refusal is None else refusal.container
            if name is None or name in buffers or not buffer_expansion.rescues(loop.sdfg, loop, name):
                return None
            buffers.append(name)
            xform.assume_private = assumed | frozenset(buffers)
            if probe(xform, loop, facts, permissive=permissive):
                return buffers
    finally:
        xform.assume_private = assumed


def refused_on_updates(loop: LoopRegion, refusal: LoopRefusal | None) -> bool:
    """Whether ``refusal`` of ``loop`` names a container the loop updates in place."""
    if refusal is None or refusal.container is None:
        return False
    return any(updates_of(state, refusal.container) for state in loop.states())


def reduce_accumulations(
    xform: LoopLift, loop: LoopRegion, facts: list[array_facts.Fact], vouched: list[str], permissive: bool = False
) -> bool:
    """Whether ``loop``, refused only on read-modify-write updates, lifts once those updates are WCR writes: the one
    place an update becomes a reduction, and only when that makes its loop a map. Converts the updates and probes
    again; a loop that still does not lift gets its updates back, unchanged.

    :param xform: the refused probe of ``loop``, whose context the conversion drops (the body changed under it).
    """
    if not refused_on_updates(loop, xform.last_refusal):
        return False
    names = rescuing_reductions(loop)
    if not names or not all_convertible(loop, names):
        return False
    before = wcr_writes(loop)
    for name in sorted(names):
        convert_updates(loop, name)
    if xform.lift_context is not None:
        for owner in [loop, *enclosing_loops(loop)]:
            xform.lift_context.loop_facts.pop(owner, None)
        xform.lift_context = None
    if xform.symbol_resolver is not None:
        xform.symbol_resolver.forget_within(loop.sdfg)
    if probe(xform, loop, facts, vouched, permissive):
        return True
    revert_updates(loop, before)
    return False


def rescuing_reductions(
    loop: LoopRegion, session: ProbeSession | None = None, refusal: LoopRefusal | None = None
) -> frozenset[str] | None:
    """The containers whose updates, as reductions, make ``loop`` a map: each one only read by its own update
    (:func:`rescuing_wcr`). ``refusal`` is the loop's recorded refusal, when the caller already probed it."""
    # avoid an import cycle: loop_to_reduce imports this module
    from dace.transformation.passes.loop_to_reduce import only_read_modify_written

    return rescuing_wcr(loop, lambda r: only_read_modify_written(loop, r.container), session, refusal)


def reduce_at_boundary(state: SDFGState, entry: nodes.MapEntry) -> int:
    """Move the reductions of the lifted map ``entry`` onto its boundary: each body writes a private accumulator, seeded
    to the operator's identity, and only the accumulator's edge to the map exit carries the WCR
    (``body -> t -> exit -(wcr)-> X[s]``). A data-dependent scatter keeps its WCR at the write. :returns: how many
    moved."""
    boundary = NormalizeWCR()
    boundary.validate = False
    sdfg = state.sdfg
    moved = sum(
        boundary.normalize_nested_node(state, nsdfg)
        for nsdfg in [n for n in state.scope_children()[entry] if isinstance(n, nodes.NestedSDFG)]
    )
    requests: dict[str, list] = {}
    moved += boundary.rewrite_wcr_sources(sdfg, state, requests)
    plain = boundary.plain_written(sdfg)
    for name, (wcr, write_once, states) in requests.items():
        if write_once and boundary.seedable_accumulator(sdfg, name, plain):
            boundary.seed_accumulator(sdfg, name, wcr, states)
    return moved


def updated_containers(loop: LoopRegion) -> set[str]:
    """Containers a tasklet in ``loop`` both reads and writes: the candidates for an in-place update."""
    names: set[str] = set()
    for state in loop.states():
        for tasklet in [n for n in state.nodes() if isinstance(n, nodes.Tasklet)]:
            reads = {e.data.data for e in state.in_edges(tasklet) if not e.data.is_empty()}
            names |= reads & {e.data.data for e in state.out_edges(tasklet) if not e.data.is_empty()}
    return names


def updates_of(state: SDFGState, name: str) -> list[tuple[SDFGState, nodes.Tasklet, AugAssignToWCR | None]]:
    """Each tasklet in ``state`` reading and writing ``name``, with the state it runs in and its WCR-matching update or
    ``None``; a nested SDFG that reads and writes ``name`` (the body of a map lifted before) is searched under the name
    its connector gives it."""
    found: list[tuple[SDFGState, nodes.Tasklet, AugAssignToWCR | None]] = []
    for node in state.nodes():
        ins = [e for e in state.in_edges(node) if not e.data.is_empty() and e.data.data == name]
        outs = [e for e in state.out_edges(node) if not e.data.is_empty() and e.data.data == name]
        if not ins or not outs:
            continue
        if isinstance(node, nodes.Tasklet):
            found.append((state, node, update_match(state, node, ins, outs)))
        elif isinstance(node, nodes.NestedSDFG):
            inner = {e.dst_conn for e in ins} & {e.src_conn for e in outs}
            if len(inner) != 1:
                # Read and written under different names: no update the nest can convert alone
                found.append((state, node, None))
                continue
            (conn,) = inner
            for inner_state in node.sdfg.states():
                found += updates_of(inner_state, conn)
    return found


def update_match(
    state: SDFGState,
    tasklet: nodes.Tasklet,
    ins: list[MultiConnectorEdge[Memlet]],
    outs: list[MultiConnectorEdge[Memlet]],
) -> AugAssignToWCR | None:
    """The update of a free tasklet (``f[j] = f[j] - d`` inside a pair loop) or one in a top-level map."""
    entry = state.entry_node(tasklet)
    if entry is not None and state.entry_node(entry) is not None:
        return None
    if len(outs) != 1:
        return None
    # The accumulator is the read of the element written; other reads of the container are operands (``table[i, k]``)
    found = AugAssignToWCR.update(tasklet, ins, outs[0])
    if found is None:
        return None
    source = state.memlet_path(found[1])[0].src
    target = state.memlet_path(outs[0])[-1].dst
    if not (isinstance(source, nodes.AccessNode) and isinstance(target, nodes.AccessNode)):
        return None
    match = {AugAssignToWCR.input: source, AugAssignToWCR.tasklet: tasklet, AugAssignToWCR.output: target}
    expr = 0
    if entry is not None:
        match[AugAssignToWCR.map_entry] = entry
        match[AugAssignToWCR.map_exit] = state.exit_node(entry)
        expr = 1
    xform = AugAssignToWCR()
    xform.setup_match(state.sdfg, state.parent_graph.cfg_id, state.block_id, match, expr, override=True)
    return xform if xform.can_be_applied(state, expr, state.sdfg, permissive=True) else None


def all_convertible(loop: LoopRegion, names: set[str]) -> bool:
    """Whether every update of every container in ``names`` becomes WCR, and each has one: the loop maps only with
    all of them."""
    for name in names:
        found = [update for st in loop.states() for update in updates_of(st, name)]
        if not found or any(xform is None for _, _, xform in found):
            return False
    return True


def convert_updates(loop: LoopRegion, name: str) -> list[tuple[SDFGState, nodes.Tasklet]]:
    """Turn every update of ``name`` in ``loop`` into WCR; :returns: the ``(state, tasklet)`` of each."""
    converted: list[tuple[SDFGState, nodes.Tasklet]] = []
    while True:
        for state in loop.states():
            found = next(((st, t, x) for st, t, x in updates_of(state, name) if x is not None), None)
            if found is not None:
                at, tasklet, xform = found
                xform.apply(at, at.sdfg)
                converted.append((at, tasklet))
                break
        else:
            return converted


def states_within(region: ControlFlowRegion) -> Iterator[SDFGState]:
    """Every state of ``region``, and of the nested SDFGs in them, at any depth."""
    for state in region.states():
        yield state
        for node in state.nodes():
            if isinstance(node, nodes.NestedSDFG):
                yield from states_within(node.sdfg)


def wcr_writes(loop: LoopRegion) -> set[int]:
    """The identities of the WCR edges a tasklet in ``loop`` writes."""
    return {
        id(edge)
        for state in states_within(loop)
        for edge in state.edges()
        if isinstance(edge.src, nodes.Tasklet) and edge.data.wcr is not None
    }


def revert_updates(loop: LoopRegion, before: set[int]) -> None:
    """Turn the WCR writes :func:`convert_updates` made in ``loop`` (those not among ``before``) back into updates:
    ``loop`` stays a loop, which runs them in order. A WCR that reduces over a map in the body stays: it is that
    map's reduction, correct in any loop."""
    for state in list(states_within(loop)):
        for edge in [e for e in state.edges() if isinstance(e.src, nodes.Tasklet) and e.data.wcr is not None]:
            if id(edge) in before or edge not in state.edges():
                continue
            tasklet = edge.src
            dst = state.memlet_path(edge)[-1].dst
            match = {WCRToAugAssign.tasklet: tasklet, WCRToAugAssign.output: dst}
            expr = 0
            if isinstance(edge.dst, nodes.MapExit):
                match[WCRToAugAssign.map_exit] = edge.dst
                expr = 1
            revert = WCRToAugAssign()
            revert.setup_match(state.sdfg, state.parent_graph.cfg_id, state.block_id, match, expr, override=True)
            if revert.can_be_applied(state, expr, state.sdfg):
                revert.apply(state, state.sdfg)


def rescuing_wcr(
    loop: LoopRegion,
    admits: Callable[[LoopRefusal], bool],
    session: ProbeSession | None = None,
    refusal: LoopRefusal | None = None,
) -> frozenset[str] | None:
    """The containers whose read-modify-writes, as WCR writes (:attr:`LoopLift.assume_wcr`), make :func:`loop_parallelizes`
    take ``loop``: each one a refusal on a dependence a WCR removes, that ``admits``. ``None`` when ``loop`` lifts as
    it stands or no such set lifts it. Changes nothing.

    :param session: the probes of the caller's unchanged graph, which the verdicts are asked of when given.
    :param refusal: the recorded refusal of the plain probe, when the caller already ran it."""
    xform = LoopLift()

    def parallelizes(loop: LoopRegion, xform: LoopLift) -> bool:
        return loop_parallelizes(loop, xform, session=session)

    if refusal is None:
        if parallelizes(loop, xform):
            return None
    else:
        xform.last_refusal = refusal
    while True:
        refusal = xform.last_refusal
        if (
            refusal is None
            or refusal.container is None
            or refusal.container in xform.assume_wcr
            or not (refusal.kind.carried or refusal.kind in (Refusal.NON_UNIQUE_WRITE, Refusal.DYNAMIC_WRITE))
            or not admits(refusal)
        ):
            return None
        xform.assume_wcr = xform.assume_wcr | {refusal.container}
        if parallelizes(loop, xform):
            return xform.assume_wcr


def probe(
    xform: LoopLift,
    loop: LoopRegion,
    facts: list[array_facts.Fact],
    vouched: list[str] | None = None,
    permissive: bool = False,
) -> bool:
    """``LoopToMap``'s probe of the matched ``loop``, retried with each container it refuses on for non-unique
    stores that the array facts prove conflict-free (:func:`array_facts.conflict_free_under_facts`) vouched
    for. The facts used are appended to ``facts``, the containers they vouched for to ``vouched``."""
    sd = loop.sdfg
    if xform.probe(permissive):
        if xform.solver_facts is not None:
            facts.extend(xform.solver_facts.used)
        return True
    vouched_arrays, vouched_reads = xform.contract_arrays, xform.contract_reads
    used: list[array_facts.Fact] = []
    try:
        # A conditional write is refused as dynamic when its index is not the iterator's: the same proof settles it
        while xform.last_refusal is not None and xform.last_refusal.kind in (
            Refusal.NON_UNIQUE_WRITE,
            Refusal.DYNAMIC_WRITE,
            Refusal.OVERLAPPING_WRITES,
        ):
            name = xform.last_refusal.container
            if name is None or name in xform.contract_arrays:
                return False
            proof = array_facts.conflict_free_under_facts(sd, loop, name, name in xform.assume_wcr)
            if proof is None:
                return False
            used += [f for f in proof if f not in used]
            # The proof also shows every read clear of the stores of other iterations (``read_bounds``)
            xform.contract_arrays = xform.contract_arrays | {name}
            xform.contract_reads = xform.contract_reads | {name}
            if xform.probe(permissive):
                # The contract's disjointness is a Z3 proof
                xform.used_solver = True
                facts.extend(used)
                if vouched is not None:
                    vouched.extend(sorted(xform.contract_arrays - vouched_arrays))
                if xform.solver_facts is not None:
                    facts.extend(f for f in xform.solver_facts.used if f not in facts)
                return True
        return False
    finally:
        xform.contract_arrays, xform.contract_reads = vouched_arrays, vouched_reads


def loop_parallelizes(
    loop: LoopRegion,
    xform: LoopLift | None = None,
    assume_private: frozenset[str] = frozenset(),
    closed_forms: dict[str, symbolic.SymbolicType] | None = None,
    session: ProbeSession | None = None,
    ignore_pin: bool = False,
) -> bool:
    """Whether :class:`ParallelizeLoops` would lift ``loop`` as the graph stands: :func:`probe` with its array-facts
    retry. Changes nothing; the one entry for a pass asking whether a loop parallelizes.

    :param xform: the instance to probe with, when the caller supplies the shared analysis (``lift_context``) or
                  reads the refusal (``last_refusal``) afterwards.
    :param assume_private: containers the caller would make iteration-private before the lift
                           (:attr:`LoopLift.assume_private`); the verdict is the one for the rewritten loop.
    :param closed_forms: symbols the caller would rewrite into closed forms of the iteration
                         (:attr:`LoopLift.closed_forms`); the verdict is the one for the rewritten loop.
    :param session: the analysis the caller's probes share (:class:`ProbeSession`), bound to ``xform``.
    :param ignore_pin: probe as if ``loop`` were not pinned sequential (:attr:`LoopLift.ignore_pin`).
    """
    xform = LoopLift() if xform is None else xform
    if session is not None:
        session.bind(xform, loop.sdfg)
    xform.loop = loop
    assumed, closed = xform.assume_private, xform.closed_forms
    xform.assume_private, xform.closed_forms = assume_private, closed_forms
    pin_ignored, xform.ignore_pin = xform.ignore_pin, ignore_pin
    try:
        return probe(xform, loop, [])
    finally:
        xform.assume_private, xform.closed_forms = assumed, closed
        xform.ignore_pin = pin_ignored


def finish(sdfg: SDFG, propagate: bool) -> None:
    """The post-lift steps: drop stale nested-SDFG symbol mappings, then propagate memlets if asked."""
    prune_stale_symbol_mappings(sdfg)
    if propagate:
        propagate_memlets_sdfg(sdfg)


def propagate_lifted(states: list[SDFGState], resolver: SymbolResolver, within: SDFG | None = None) -> None:
    """Propagate ``states``, those of maps lifted and not yet propagated (those in ``within`` only, if given), and
    drop them from the list; deepest SDFG first: a state's nested body then holds maps whose memlets are propagated,
    not loops to propagate over."""

    def depth(state: SDFGState) -> int:
        found, sd = 0, state.sdfg
        while sd.parent_sdfg is not None:
            found, sd = found + 1, sd.parent_sdfg
        return found

    pending = [st for st in dict.fromkeys(states) if within is None or st.sdfg is within]
    states[:] = [st for st in states if st not in pending]
    # A loop lifted since moved the state into its body: it is there, in the lifted SDFG
    present = {st: None for st in pending if st in st.parent_graph.nodes()}

    def covered(state: SDFGState) -> bool:
        # Propagating a state propagates every SDFG nested in it again, whole
        sd = state.sdfg
        while sd.parent_sdfg is not None:
            if sd.parent in present:
                return True
            sd = sd.parent_sdfg
        return False

    for state in sorted(present, key=depth, reverse=True):
        if not covered(state):
            propagate_memlets_state(state.sdfg, state, resolver)


def names_any(refusal: LoopRefusal, names: set[str]) -> bool:
    """Whether a subset ``refusal`` names holds one of ``names``."""
    return any(
        str(sym) in names
        for subset in (*refusal.writes, *refusal.reads)
        if subset is not None
        for sym in subset.free_symbols
    )


def prune_stale_symbol_mappings(sdfg: SDFG) -> int:
    """Drop nested-SDFG ``symbol_mapping`` entries the callee no longer needs.

    A lift moves the loop's interstate assignments INTO the new body, so a symbol the enclosing
    SDFG used to receive from outside can end up produced inside it and stop being free there. The
    node wrapping that SDFG still maps it -- and a mapping's VALUE is what keeps a name alive in the
    CALLER -- so the entry holds a symbol one level up that nothing defines any more. It sits
    harmless until that scope is itself nested, which then has no value to pass for it: azimint_naive
    fails validation with ``Missing symbols on nested SDFG: ['__map_fusion___tmp0', ...]``, one lift
    making the entry stale and a later one tripping over it.

    A symbol the callee only declares, or assigns before use, needs no value: the test is the one validation warns by.
    A dropped symbol loses its declaration in the callee too, which would otherwise count as a free symbol there.
    Bottom-up, because pruning a node's mapping can retire its parent's entry too.

    :param sdfg: the SDFG to clean, recursively.
    :returns: how many entries were dropped.
    """
    removed = 0
    for block in sdfg.all_control_flow_blocks():
        if not isinstance(block, SDFGState):
            continue
        for node in block.nodes():
            if not isinstance(node, nodes.NestedSDFG):
                continue
            removed += prune_stale_symbol_mappings(node.sdfg)
            keep = node.sdfg.used_symbols(all_symbols=False) | node.sdfg.arrays.keys()
            keep |= node.sdfg.symbols.keys() & node.sdfg.constants_prop.keys()
            # A connector's descriptor is compared in the caller's symbols, so its symbols stay mapped even when
            # the callee holds them as compile-time constants (``SDFG.specialize``), which ``free_symbols`` omits.
            for conn in node.in_connectors.keys() | node.out_connectors.keys():
                if conn in node.sdfg.arrays:
                    keep |= {str(sym) for sym in node.sdfg.arrays[conn].free_symbols}
            assigned = {name for edge in node.sdfg.all_interstate_edges() for name in edge.data.assignments}
            for key in [k for k in node.symbol_mapping if k not in keep]:
                del node.symbol_mapping[key]
                if key in node.sdfg.symbols and key not in assigned:
                    node.sdfg.remove_symbol(key)
                removed += 1
    return removed
