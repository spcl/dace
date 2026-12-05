# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Standalone parallelization-preparation passes.

These rewrite loops so that ``LoopToMap`` can parallelize more of them. They are
plain :class:`~dace.transformation.pass_pipeline.Pass` objects so the
``parallelize`` pipeline (and anyone else) can just compose them:

- :class:`ShortLoopUnroll` -- fully unroll constant-trip loops with at most
  ``unroll_limit`` iterations, turning small recurrence / reduction loops into
  inline straight-line code instead of atomically-parallelized maps.
- :class:`BestEffortLoopPeeling` -- index-set-split a loop at a point DERIVED from its body
  (an ``if i == x`` guard, a broadcast read's conflicting index), pruning the now-dead
  boundary guard from each segment (``peel_limit`` 0 disables the pass).
- :class:`ModuloBandSplit` -- peel or band-split a wrapping body modulo into its floor-correct
  affine bands, before the first lift; ``peel_limit`` bounds the peel (0 disables the pass).

Transformation classes are imported lazily inside the methods: importing them at
module load would cycle (this package is imported by the transformations those
imports pull in).
"""

import ast
import contextlib
from collections.abc import Callable, Iterator
from typing import Any

import sympy

from dace import properties, symbolic
from dace.optionals import required
from dace.sdfg import SDFG, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.narrowing import as_basic, as_expr, config_int
from dace.sdfg.sdfg import forget_all_facts, memoize_facts
from dace.sdfg.state import (
    BreakBlock,
    ConditionalBlock,
    ControlFlowRegion,
    LoopRegion,
    SDFGState,
    SymbolResolver,
    enclosing_region_symbols,
)
from dace.transformation import pass_pipeline as ppl

#: Default trip-count threshold below which a constant-trip loop is unrolled
#: (``optimizer.canonicalization.unroll_limit``).
DEFAULT_UNROLL_LIMIT = config_int("optimizer", "canonicalization", "unroll_limit")
DEFAULT_UNROLL_TASKLET_BUDGET = config_int("optimizer", "canonicalization", "unroll_tasklet_budget")
#: Default maximum number of iterations peeled (per side) when searching for a
#: peel that unblocks parallelization (``optimizer.canonicalization.peel_limit``).
DEFAULT_PEEL_LIMIT = config_int("optimizer", "canonicalization", "peel_limit")
#: Modulo spellings the peel rewrite folds; ``CMod`` only over a nonnegative band.
_MODULO_FUNC_NAMES = frozenset({"Mod", "py_mod", "ftn_modulo", "CMod"})


def _loops(sdfg: SDFG):
    return [r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable]


class _Surviving:
    """The loops of ``sdfg`` when created, each yielded only while still in ``sdfg``: a rewrite of an earlier one
    replaces it, and the loops nested in it, with copies. Call :meth:`changed` after each rewrite."""

    def __init__(self, sdfg: SDFG):
        self.sdfg = sdfg
        self.loops = _loops(sdfg)
        self.live: set[int] | None = None

    def changed(self) -> None:
        self.live = None

    def __iter__(self) -> Iterator[LoopRegion]:
        for loop in self.loops:
            if self.live is None:
                self.live = {id(l) for l in _loops(self.sdfg)}
            if id(loop) in self.live:
                yield loop


def _loops_in(loop: LoopRegion) -> list[LoopRegion]:
    """``loop`` and the loops nested in it, nested SDFGs excluded (what :func:`_loops` lists of a graph holding only
    ``loop``)."""
    return [r for r in loop.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable]


#: Largest loop nest, in control-flow blocks, the split search probes. A split it takes duplicates the nest in the
#: program: CLOUDSC's level loop (3475 blocks; the next largest loop has 79) cost 170 s of search per
#: canonicalization when the search still copied the nest per candidate, and its split, before the count stopped
#: scoring copies, doubled the 8000-line function g++ spends minutes on. The kernels a split unblocks (TSVC's
#: boundary conflicts) are a few dozen blocks.
SPLIT_SEARCH_MAX_BLOCKS = 1024


def _as_symbolic(expr):
    """``expr`` as a sympy expression, skipping the print-and-reparse round trip when it already is
    one. Subset bounds are stored symbolic, so ``pystr_to_symbolic(str(bound))`` returns the very
    same expression after printing it -- and sympy's printer is not cheap (30% of this pass's time
    on CloudSC). A ``SymExpr`` is NOT a ``sympy.Basic`` and still goes through the round trip, which
    is what picks its main expression out."""
    if isinstance(expr, sympy.Basic):
        return expr
    return symbolic.pystr_to_symbolic(str(expr))


def _retyped(expr, sdfg, scoped: dict[str, Any] | None = None):
    """``expr`` with every free symbol re-bound to the dtype ``sdfg`` declares for it.

    A loop bound lives in a STRING-backed property, so recovering one re-parses it, and
    ``pystr_to_symbolic`` mints ``DEFAULT_SYMBOL_TYPE`` symbols from the bare names it finds. A
    memlet subset is stored symbolic and keeps the dtype the program declared. A symbol's dtype is
    part of its identity (``symbol._hashable_content``), so those are two DIFFERENT symbols of one
    name and ``N - N`` never collapses to ``0`` -- not even under ``sympy.simplify``. Every band /
    sign proof that compares a bound against a subset then fails for a reason that has nothing to
    do with the program: ``ext_modular_wrap`` (``a[(i + K) % N]``) finds its split point at
    ``x = N - 1`` and rejects it, because proving the near half in band ``0`` asks whether
    ``N - 1 - (N - 1) >= 0`` and the two ``N``s do not cancel. It keeps its sequential loop and
    runs 250x slower than the un-canonicalized form.

    Re-binding to ``sdfg.symbols`` -- the declaration both spellings were meant to carry -- is what
    makes the comparison well-typed. Signs and integrality are the SDFG's facts, which name the symbol, so
    retyping it weakens no proof.
    """
    if sdfg is None or not isinstance(expr, sympy.Basic):
        return expr
    repl = {}
    for sym in expr.free_symbols:
        if not isinstance(sym, symbolic.symbol):
            continue
        # ``scoped`` first: a loop iterator is typed by its loop, which no symbol table declares.
        declared = scoped[sym.name] if scoped is not None and sym.name in scoped else sdfg.symbols.get(sym.name)
        if declared is None or declared == sym.dtype:
            continue
        repl[sym] = symbolic.symbol(sym.name, dtype=declared)
    return expr.subs(repl) if repl else expr


def _unified(expr, *context):
    """``expr`` with each free symbol re-spelled as the flavour ``context`` uses for that name.

    Complements :func:`_retyped`, for the comparisons where no single declaration is authoritative
    for both sides: a memlet-borne modulus and a string-recovered loop bound reach
    :meth:`_modulo_to_affine` in whatever flavour their own stage minted, and either one can be the
    odd one out (which one drifts depends on how far ``replace_dict`` has normalised the graph). A
    sign proof does not care WHICH width it reasons in -- it cares that two occurrences of one name
    are one symbol, or ``N - N`` never cancels and the band test fails on a well-formed program.

    The widest dtype in ``context`` wins, so unifying never narrows an expression that a later
    stage reads back.
    """
    if not isinstance(expr, sympy.Basic):
        return expr
    widest: dict[str, Any] = {}
    for other in context:
        for sym in as_basic(other).free_symbols if isinstance(other, (sympy.Basic, symbolic.SymExpr)) else ():
            if not isinstance(sym, symbolic.symbol):
                continue
            best = widest.get(sym.name)
            if best is None or sym.dtype.bytes > best.dtype.bytes:
                widest[sym.name] = sym
    repl = {
        sym: widest[sym.name]
        for sym in expr.free_symbols
        if isinstance(sym, symbolic.symbol) and sym.name in widest and widest[sym.name].dtype != sym.dtype
    }
    return expr.subs(repl) if repl else expr


def _is_zero(expr) -> bool:
    """Whether ``expr`` is identically zero -- the zero test the index-solving below needs.

    ``sympy.expand`` is the cheap sufficient normalizer for the affine index differences tested
    here; ``sympy.simplify`` decides the same cases but runs its full cancel/factor/powsimp
    pipeline, costing ~13ms per distinct expression even for something as small as ``i - j``. That
    was 8.5s of the 21s this pass spent on CloudSC, and expand agreed with simplify on every one of
    the 53504 zero tests measured there."""
    if not isinstance(expr, sympy.Basic):
        return expr == 0
    return expr == 0 or sympy.expand(expr) == 0


def _unique_block_label(sdfg: SDFG, base: str) -> str:
    """A control-flow-block label not currently used anywhere in ``sdfg``."""
    import itertools

    existing = {b.label for b in sdfg.all_control_flow_blocks()}
    for n in itertools.count():
        cand = f"{base}_p{n}"
        if cand not in existing:
            return cand


def _constant_trip_count(loop: LoopRegion, sdfg: SDFG) -> int | None:
    """The exact iteration count of ``loop`` if it is constant, else ``None``.

    Ascending strides only: the ``stride_val <= 0`` bail deliberately declines DESCENDING loops, which
    this pass therefore never unrolls (they fall through to LoopToMap). ``LoopUnroll`` itself does
    handle a negative stride; widening this gate to match is a behaviour change for the pipelines that
    embed the pass, not part of that fix. With the bail in place the ``+ 1`` below is only ever reached
    for a positive stride, where it is the correct inclusive-end adjustment."""
    from dace.transformation.passes.analysis import loop_analysis

    start = loop_analysis.get_init_assignment(loop)
    end = loop_analysis.get_loop_end(loop)
    stride = loop_analysis.get_loop_stride(loop)
    if start is None or end is None or stride is None or not loop.loop_variable:
        return None
    if symbolic.issymbolic(stride, sdfg.constants) or symbolic.issymbolic(end - start, sdfg.constants):
        return None
    try:
        stride_val = int(symbolic.evaluate(stride, sdfg.constants))
        diff = int(symbolic.evaluate(end - start + 1, sdfg.constants))
    except (TypeError, ValueError):
        return None
    if stride_val <= 0 or diff <= 0:
        return None
    return len(range(0, diff, stride_val))


def _loop_depth(loop: LoopRegion) -> int:
    """Nesting depth: number of enclosing control-flow regions up to the root SDFG. Used to order
    unrolling deepest-first (bottom-up)."""
    depth = 0
    graph = loop.parent_graph
    while graph is not None and not isinstance(graph, SDFG):
        depth += 1
        graph = graph.parent_graph
    return depth


def _body_references_symbol(region: ControlFlowRegion, name: str) -> bool:
    """Whether ``name`` is a free symbol anywhere in ``region``'s own blocks/edges. Recurses into
    conditional branches and nested regions; does NOT look at ``region``'s own header if it is
    itself a loop (``LoopRegion.used_symbols`` already strips its own iterate as "defined", which
    is the wrong question here -- this asks whether the BODY reads it)."""
    for block in region.nodes():
        if isinstance(block, SDFGState):
            if name in block.used_symbols(all_symbols=True):
                return True
        elif isinstance(block, ConditionalBlock):
            for cond, branch in block.branches:
                if cond is not None and name in cond.get_free_symbols():
                    return True
                if _body_references_symbol(branch, name):
                    return True
        elif isinstance(block, ControlFlowRegion):
            if _body_references_symbol(block, name):
                return True
    for e in region.edges():
        if e.data is not None and name in e.data.used_symbols(all_symbols=True):
            return True
    return False


def _unfusable_branchy_body(loop: LoopRegion) -> bool:
    """Whether unrolling ``loop`` would clone identical, branch-separated bodies that
    ``_local_state_fusion`` cannot re-merge.

    Unrolling substitutes the iterate, so a body that never names it clones verbatim across
    iterations; if that body is also branchy, the clones stay split across conditional-branch
    states and local state fusion re-merges none of them (npbench ``crc16``: 11 states -> 46, no
    map gained -- pure unroll cost with nothing to show for it). A body that DOES name the iterate
    is worth unrolling even when branchy: substitution can fold the guard to a constant and prune
    a whole branch."""
    if not any(isinstance(b, ConditionalBlock) for b in loop.all_control_flow_blocks()):
        return False
    return not _body_references_symbol(loop, loop.loop_variable)


def _local_state_fusion(sdfg: SDFG, region) -> int:
    """Fuse adjacent states within ``region``'s subtree only (StateFusionExtended), leaving the rest
    of the SDFG untouched. Interstate matching ignores ``apply_transformations``' ``states=`` filter,
    so drive the fusion on each adjacent pair directly. Returns the number fused."""
    from dace.transformation.interstate.state_fusion_with_happens_before import StateFusionExtended

    fused = 0
    # Collected ONCE. State fusion merges two states inside a region; it neither creates nor
    # removes a control-flow region, so this list -- and each region's ``cfg_id`` below -- stays
    # valid across every fusion in this call. Rebuilding it per fusion re-walked the whole subtree,
    # including nested SDFGs -- 3.5% of the CloudSC parallelize pipeline spent re-deriving a list
    # that could not have changed.
    cfrs = [region] + list(region.all_control_flow_regions(recursive=True))
    # One instance, reused. ``setup_match(..., override=True)`` with the state OBJECTS resolves the
    # match by identity (``PatternNode.__get__`` returns a non-int subgraph value as-is), so a probe
    # pays neither the ``cfg_list.index(self)`` inside ``cfg_id`` nor the ``node_id`` linear scan
    # that the classmethod entry points (``can_be_applied_to``/``apply_to``) redo per candidate.
    # Mirrors ``sdutil.fuse_states``.
    xform = StateFusionExtended()
    # Only fusions run in here: see ``fuse_states``.
    xform.region_facts = {}
    xform.side_effect_cache = {}
    xform.shape_cache = {}
    for cfr in cfrs:
        cfg_id = cfr.cfg_id
        applied = True
        # A restart below re-reads the pairs refused so far only once a fusion touched them
        refused = set()
        while applied:
            applied = False
            # RESTART the region's edge scan after each fusion, rather than carrying on past the
            # fused pair. State fusion is NOT confluent: fusing a pair can make a neighbouring pair
            # illegal, so which pairs are tried first decides which fixpoint is reached, and both
            # orders are fixpoints. Skipping both endpoints for the rest of a sweep fuses a
            # disjoint MATCHING per sweep, which pairs a chain up from the outside instead of
            # collapsing it left to right, and settles on a coarser partition. Measured on CloudSC:
            # the matching leaves 308 zqlhs_index access nodes where restarting leaves 273, and the
            # two extra copies of ``zqlhs_index_2``/``_3`` are then shared across the unrolled LU
            # bodies, so PrivatizeScalars cannot privatize them and LoopToMap refuses the 30 loops
            # that write them -- 314 lifted maps down to 282. Restarting costs nothing measurable
            # (22.7s -> 23.0s for the unroll): the saving in this function is the region list and
            # the reused transformation above, not the truncated scan.
            for edge in list(cfr.edges()):
                u, v = edge.src, edge.dst
                if (u, v) in refused or not (isinstance(u, SDFGState) and isinstance(v, SDFGState)):
                    continue
                candidate = {StateFusionExtended.first_state: u, StateFusionExtended.second_state: v}
                xform.setup_match(sdfg, cfg_id, -1, candidate, 0, override=True)
                if not xform.can_be_applied(cfr, 0, sdfg, permissive=False):
                    refused.add((u, v))
                    continue
                xform.fuse(cfr, sdfg)
                refused = sdutil.refusals_after_fusion(cfr, refused, u, v)
                fused += 1
                applied = True
                break
    return fused


def loop_body_census(loop: LoopRegion) -> tuple[int, bool]:
    """(tasklets, holds a map) over every state ``loop`` holds, map bodies and nested SDFGs included."""
    tasklets, holds_map = 0, False
    states = list(loop.states())
    while states:
        for node in states.pop().nodes():
            if isinstance(node, nodes.MapEntry):
                holds_map = True
            elif isinstance(node, nodes.Tasklet):
                tasklets += 1
            elif isinstance(node, nodes.NestedSDFG):
                states.extend(node.sdfg.states())
    return tasklets, holds_map


def lifts_to_map(loop: LoopRegion) -> bool:
    """Whether LoopToMap would turn ``loop`` into a map (its iterations independent)."""
    from dace.transformation.interstate.loop_to_map import LoopToMap

    try:
        return LoopToMap.can_be_applied_to(sdfg=loop.sdfg, loop=loop)
    except Exception:
        return False


@properties.make_properties
class ShortLoopUnroll(ppl.Pass):
    """Fully unroll every constant-trip loop with at most ``unroll_limit`` iterations.

    Unrolls **bottom-up** (deepest loops first) and fuses the freshly unrolled states back down right
    after each unroll -- scoped to just the touched region, not the whole SDFG. So an enclosing loop
    deepcopies an already-compacted, loop-free body instead of a fan-out of one-state-per-iterate
    sub-loops: far less deepcopy volume and no intermediate blow-up (measured 6.5x faster on CloudSC vs
    unroll-then-global-fuse), so it is unconditional.

    A loop whose body holds more than ``unroll_tasklet_budget`` tasklets, map bodies counted, stays rolled:
    sw4_rhs4sg's unrolls cloned map bodies from 7541 to 87343 nodes that every later canonicalize stage walked.
    A small body over maps unrolls when its iterations depend on each other (CloudSC's 4- and 5-trip species
    scans around column maps: the copies' maps fuse instead of each iteration launching its own); a parallel
    loop over maps stays rolled for LoopToMap. Inner loops do not block an unroll;
    CloudSC's species loops hold symbolic inner loops, and at most 80 tasklets. One run adds at most as many tasklets as the
    program held, so the program at most doubles; the deepest loops spend that allowance first."""

    CATEGORY: str = "Optimization Preparation"

    unroll_limit = properties.Property(
        dtype=int,
        default=DEFAULT_UNROLL_LIMIT,
        desc="Fully unroll constant-trip loops with at most this many iterations (0 disables).",
    )

    unroll_tasklet_budget = properties.Property(
        dtype=int,
        default=DEFAULT_UNROLL_TASKLET_BUDGET,
        desc="Leave a loop rolled when its body, map bodies included, holds more than this many tasklets.",
    )

    def __init__(
        self, unroll_limit: int = DEFAULT_UNROLL_LIMIT, unroll_tasklet_budget: int = DEFAULT_UNROLL_TASKLET_BUDGET
    ):
        self.unroll_limit = unroll_limit
        self.unroll_tasklet_budget = unroll_tasklet_budget

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self):
        return set()

    def eligible(self, loop: LoopRegion, sdfg: SDFG, trips: dict[LoopRegion, int | None]) -> bool:
        """Whether ``loop`` passes every gate short of LoopUnroll's own applicability check."""
        if loop not in trips:
            trips[loop] = _constant_trip_count(loop, sdfg)
        trip = trips[loop]
        if trip is None or trip > self.unroll_limit:
            return False
        tasklets, holds_map = loop_body_census(loop)
        if tasklets > self.unroll_tasklet_budget:
            return False  # a large body clones too much; leave for LoopToMap
        if holds_map and lifts_to_map(loop):
            return False  # a parallel loop over maps is one map nest; unrolled, each copy is a launch
        return not _unfusable_branchy_body(loop)  # a branchy body local fusion cannot re-merge

    @staticmethod
    def unroll_one(loop: LoopRegion) -> bool:
        """Unroll ``loop``; False, graph untouched, when LoopUnroll refuses it.

        Applicability is decided before any mutation, so the rewrite either completes or the graph stays as it was;
        an exception inside ``apply`` propagates. ``annotate=False`` skips the per-apply full-SDFG propagation; the
        pass propagates once at its end.
        """
        from dace.transformation.interstate.loop_unroll import LoopUnroll

        try:
            if not LoopUnroll.can_be_applied_to(sdfg=loop.sdfg, loop=loop):
                return False
        except Exception:
            return False
        LoopUnroll().apply_to(sdfg=loop.sdfg, loop=loop, annotate=False, verify=False)
        return True

    def apply_pass(self, sdfg: SDFG, _pipeline_results: dict[str, Any]) -> int | None:
        """Unroll short constant-trip loops.

        Re-collects after each unroll since unrolling rewrites the control-flow
        structure (and may expose newly-constant inner loops).

        :returns: The number of loops unrolled, ``None`` when the SDFG was left untouched.
        """
        if self.unroll_limit <= 0:
            return None
        unrolled = 0
        # Trip count per loop OBJECT, for this call. It reads only the loop header and
        # ``sdfg.constants``; no step here rewrites a live loop's header (an unroll substitutes
        # into fresh copies), and the keys stay referenced, so no id is reused.
        trips: dict[LoopRegion, int | None] = {}
        # Loops LoopUnroll refused. The gates are re-judged every level instead: unrolling inner
        # loops can fold a guard away and make a branchy body unrollable.
        refused: set[LoopRegion] = set()
        # Cost model: one run adds at most as many tasklets as the program held (at least the per-loop budget), so
        # unrolling at most doubles the program; a loop whose clones would overdraw the allowance stays rolled.
        allowance = max(
            self.unroll_tasklet_budget,
            sum(1 for node, parent in sdfg.all_nodes_recursive() if isinstance(node, nodes.Tasklet)),
        )
        while True:
            # One LEVEL at a time: every eligible loop at the deepest eligible depth unrolls, then each
            # region that received clones is fused once, then the next innermost level is judged. The
            # per-unroll re-sort and re-fusion this replaces repeated both for every single unroll.
            eligible = [loop for loop in _loops(sdfg) if loop not in refused and self.eligible(loop, sdfg, trips)]
            if not eligible:
                break
            depth = max(_loop_depth(loop) for loop in eligible)
            touched: list[ControlFlowRegion] = []
            for loop in [loop for loop in eligible if _loop_depth(loop) == depth]:
                parent = loop.parent_graph
                added = (trips[loop] - 1) * loop_body_census(loop)[0]
                if added > allowance:
                    refused.add(loop)  # its clones would overdraw the growth allowance
                    continue
                if not self.unroll_one(loop):
                    refused.add(loop)  # not unrollable in this context; leave it for LoopToMap
                    continue
                unrolled += 1
                allowance -= added
                if parent is not None and all(parent is not seen for seen in touched):
                    touched.append(parent)
            for region in touched:
                # Compact the just-unrolled clones before an enclosing loop deepcopies them.
                _local_state_fusion(sdfg, region)
        if unrolled:
            # Propagate once, at the end of the pass (not per-apply).
            from dace.sdfg.propagation import propagate_memlets_sdfg

            propagate_memlets_sdfg(sdfg)
            return unrolled
        return None


@properties.make_properties
class BestEffortLoopPeeling(ppl.Pass):
    """Best-effort index-set splitting and peeling that unblocks parallelization.

    Split points are DERIVED from the body -- an equality guard's value, a broadcast read's
    conflicting index -- rather than enumerated blindly, so the body nominates the few cuts
    worth trying. Those candidates are still probed -- each segment on the loop itself, under
    the segment's header and restored after the probe -- and only the one unblocking the most
    maps is built. A loop the body nominates nothing for is left alone: sequential and correct.

    Peeling is what a split at a boundary point degenerates to (``_split_loop_at`` drops the
    empty side), so there is no separate boundary-peel stage. A wrapping body modulo is
    :class:`ModuloBandSplit`'s, which shares this class's split and peel machinery.

    This pass is a preparation pass: it only COUNTS what ``LoopToMap`` *could* parallelize via
    ``can_be_applied_to``, never applying it. The actual parallelization is the pipeline's job.
    """

    CATEGORY: str = "Optimization Preparation"

    peel_limit = properties.Property(
        dtype=int,
        default=DEFAULT_PEEL_LIMIT,
        desc="Bounds the wrapping-modulo peel to 1..peel_limit iterations (front/back/both), keeping "
        "the smallest peel that folds the wrap away; a shorter loop keeps its form behind a runtime check "
        "(0 disables).",
    )

    validate = properties.Property(
        dtype=bool,
        default=False,
        desc="Validate the SDFG once after the pass rewrote it. The candidate copies the searches probe are not "
        "validated: a whole-SDFG walk per candidate was the largest single cost of the pass.",
    )

    def __init__(
        self, peel_limit: int = DEFAULT_PEEL_LIMIT, segments: list[LoopRegion] | None = None, validate: bool = False
    ):
        self.peel_limit = peel_limit
        self.validate = validate
        # When given, receives every loop a rewrite left behind, so a later pass can revisit only those.
        self._segments = segments

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self):
        return set()

    def _peel_one_loop(self, sdfg: SDFG, loop: LoopRegion, count: int, direction: str) -> bool:
        """Peel ``count`` iterations off ``loop`` (``'front'`` / ``'back'`` /
        ``'both'``). Returns whether it peeled. Does NOT prune -- callers prune.

        Uses ``verify=False`` so loops with symbolic bounds (where peeling a
        boundary is most useful) are not rejected by ``LoopUnroll``'s
        constant-size gate; infeasible loops simply raise and are skipped.
        """
        from dace.transformation.interstate.loop_peeling import LoopPeeling

        sides = self._peel_sides(loop, count, direction)
        did = False
        for idx, begin in enumerate(sides):
            try:
                if idx > 0:
                    # LoopPeeling names the peeled iteration regions after the loop
                    # label; a second peel on the same loop would reuse those names.
                    # Relabel the remainder loop first so front/back peels differ.
                    loop.label = _unique_block_label(loop.sdfg, loop.label)
                # Properties must go through ``options=`` -- bare kwargs are not
                # applied, leaving ``count`` at LoopUnroll's default 0 (a no-op).
                LoopPeeling().apply_to(
                    sdfg=loop.sdfg, loop=loop, verify=False, options={"count": count, "begin": begin}
                )
                did = True
            except Exception:
                continue
        return did

    @staticmethod
    def _peel_sides(loop: LoopRegion, count: int, direction: str) -> list[bool]:
        """The ``begin`` flags of the :class:`~dace.transformation.interstate.loop_peeling.LoopPeeling` applications a
        ``count`` x ``direction`` peel of ``loop`` makes (``[]`` when it must not peel)."""
        from dace.transformation.passes.analysis import loop_analysis

        # ``verify=False`` in :meth:`_peel_one_loop` skips LoopUnroll's own refusal of a loop with a break or continue.
        if loop_analysis.loop_jumps(loop):
            return []
        sides = {"front": [True], "back": [False], "both": [True, False]}[direction]
        # A loop short enough to be fully consumed by the peel is the unroll
        # pass's job, not peeling's.
        trip = _constant_trip_count(loop, loop.sdfg)
        if trip is not None and trip <= count * len(sides):
            return []
        return sides

    def _peel_loops(self, sdfg: SDFG, count: int, direction: str) -> int:
        """Peel every peelable loop in ``sdfg`` (used directly in tests). Prunes
        the dead boundary guards a peel leaves behind."""
        peeled = sum(int(self._peel_one_loop(sdfg, loop, count, direction)) for loop in _loops(sdfg))
        if peeled:
            self._clean_peeled_remainder(sdfg)
        return peeled

    def _equality_guard_values(self, loop: LoopRegion):
        """Loop-invariant values ``x`` for which the body has an ``if i == x`` guard
        (or ``x == i``). These are index-set-split points: a special-case iteration
        that blocks parallelization can be carved out as [start, x-1] + {x} + [x+1,
        end] (a boundary ``x`` simply drops the empty side -- see
        :meth:`_split_loop_at`). ``x`` must not depend on the loop variable."""
        ivar_sym = symbolic.pystr_to_symbolic(loop.loop_variable)
        values = []
        for cb in [b for b in loop.all_control_flow_blocks() if isinstance(b, ConditionalBlock)]:
            for cond, _ in cb.branches:
                if cond is None:
                    continue
                try:
                    node = cond.code[0]
                except (AttributeError, IndexError, TypeError):
                    continue
                if isinstance(node, ast.Expr):
                    node = node.value
                if not isinstance(node, ast.Compare) or len(node.ops) != 1 or not isinstance(node.ops[0], ast.Eq):
                    continue
                left, right = node.left, node.comparators[0]

                def is_ivar(n):
                    return isinstance(n, ast.Name) and n.id == loop.loop_variable

                if is_ivar(left) and not is_ivar(right):
                    other = right
                elif is_ivar(right) and not is_ivar(left):
                    other = left
                else:
                    continue
                try:
                    x = symbolic.pystr_to_symbolic(ast.unparse(other))
                except Exception:
                    continue
                if symbolic.free_symbol_like(x, ivar_sym) is None and x not in values:
                    values.append(x)
        return values

    #: First iteration of the SECOND segment for ``i <op> k`` and the mirrored ``k <op> i``, as an
    #: offset from the compared value -- the split point a two-way :meth:`_split_loop_at` wants,
    #: which puts the run where the guard holds in one segment and the run where it does not in the
    #: other. Each side's guard is then constant over its own range, so the remainder cleanup drops
    #: the contradiction and lifts the tautology.
    _RANGE_GUARD_BOUNDARY = {
        (ast.Lt, False): 0,  # i < k  holds below k, so k opens the false run
        (ast.LtE, False): 1,  # i <= k holds through k
        (ast.Gt, False): 1,  # i > k  starts at k+1
        (ast.GtE, False): 0,  # i >= k starts at k
        (ast.Gt, True): 0,  # k > i  == i < k
        (ast.GtE, True): 1,  # k >= i == i <= k
        (ast.Lt, True): 1,  # k < i  == i > k
        (ast.LtE, True): 0,  # k <= i == i >= k
    }

    def range_guard_split_points(self, loop: LoopRegion):
        """Split points for an ``if i < k`` style guard that holds over a PREFIX or SUFFIX of the
        iteration space, rather than the single iteration ``if i == k`` carves out.

        The canonical "peel to eliminate the comparison" case. Split TWO-WAY, not into singletons:
        ``if i < 2`` over ``range(N)`` becomes the loop ``[0, 1]`` plus the loop ``[2, N-1]``, so the
        guarded run stays one loop that a later ``ShortLoopUnroll`` may or may not unroll, rather
        than this pass deciding to unroll it here by emitting an iteration per segment.

        Either way the guard is constant over each segment, so :meth:`_prune_dead_loop_branches`
        drops it -- leaving a body with nothing left to block ``LoopToMap``.

        Liberal by design, like the other candidate sources: :meth:`_best_split_for` probes each
        candidate and keeps one only if it unblocks strictly more maps.
        """
        ivar_sym = symbolic.pystr_to_symbolic(loop.loop_variable)
        values = []
        for cb in [b for b in loop.all_control_flow_blocks() if isinstance(b, ConditionalBlock)]:
            for cond, _ in cb.branches:
                if cond is None:
                    continue
                try:
                    node = cond.code[0]
                except (AttributeError, IndexError, TypeError):
                    continue
                if isinstance(node, ast.Expr):
                    node = node.value
                if not isinstance(node, ast.Compare) or len(node.ops) != 1:
                    continue
                left, right = node.left, node.comparators[0]

                def is_ivar(n):
                    return isinstance(n, ast.Name) and n.id == loop.loop_variable

                def mentions_ivar(n):
                    return any(is_ivar(sub) for sub in ast.walk(n))

                if mentions_ivar(left) and not mentions_ivar(right):
                    varying, other, mirrored = left, right, False
                elif mentions_ivar(right) and not mentions_ivar(left):
                    varying, other, mirrored = right, left, True
                else:
                    continue
                offset = self._RANGE_GUARD_BOUNDARY.get((type(node.ops[0]), mirrored))
                if offset is None:
                    continue
                try:
                    if is_ivar(varying):
                        x = as_expr(symbolic.pystr_to_symbolic(ast.unparse(other))) + offset
                    else:
                        # A monotone guard (``i * 8192 < N``, ``i * i < N``) flips where it crosses its bound.
                        x = symbolic.guard_crossing(
                            ast.unparse(varying),
                            loop.loop_variable,
                            ast.unparse(other),
                            strict=offset == 0,
                            facts=SymbolResolver().facts_at(loop),
                        )
                except Exception:
                    continue
                if x is None:
                    continue
                if symbolic.free_symbol_like(x, ivar_sym) is None and x not in values:
                    values.append(x)
        return values

    @staticmethod
    def point_accesses(loop: LoopRegion):
        """``(reads, writes)`` over ``loop``'s whole body, each ``{array: {ndrange: subset}}``.

        Keyed by the subset's own ranges, so the same access repeated across the body (and across
        the states an ENCLOSING loop re-scans) is solved once instead of once per occurrence -- a
        dropped duplicate can only re-derive a split point a caller already holds. Insertion order
        is kept, so the candidate order callers tie-break on is deterministic.

        An EMPTY memlet is a happens-before edge, not an access, and carries no subset to solve
        against; it is skipped first so its absent data/subset is never taken for a whole-array
        access."""
        reads: dict[Any, dict] = {}
        writes: dict[Any, dict] = {}
        for state in loop.states():
            if not isinstance(state, SDFGState):
                continue
            for node in state.data_nodes():
                for e in state.in_edges(node):
                    m = e.data
                    if m is not None and not m.is_empty() and m.data is not None and m.subset is not None:
                        writes.setdefault(m.data, {}).setdefault(tuple(m.subset.ndrange()), m.subset)
                for e in state.out_edges(node):
                    m = e.data
                    if m is not None and not m.is_empty() and m.data is not None and m.subset is not None:
                        reads.setdefault(m.data, {}).setdefault(tuple(m.subset.ndrange()), m.subset)
        return reads, writes

    def direction_flip_split_points(self, loop: LoopRegion):
        """Iteration values ``x`` where a per-iteration READ and a per-iteration WRITE to the same
        array swap dependence direction -- the crossover solved by :meth:`solve_index_crossover`.

        The sibling of :meth:`_broadcast_conflict_split_points`, which handles a loop-INVARIANT
        read index; here BOTH indices move with the loop variable, so what the body nominates is a
        crossover rather than a single colliding iteration (TSVC s281, ``a[i] = a[N-1-i] + ...``:
        the write is later than the aliasing read below ``(N-1)/2`` and earlier above it, so the
        loop is neither a pure anti-dependence nor a pure true dependence and no single-direction
        rewrite fixes it -- but each side of the crossover has read and write sets that no longer
        meet).

        Liberal by design: :meth:`_best_split_for` probes every candidate and keeps only one that
        raises the count of loops ``LoopToMap`` can prove parallel, so a candidate that unblocks
        nothing is discarded rather than trusted.
        """
        ivar = symbolic.pystr_to_symbolic(loop.loop_variable)
        reads, writes = self.point_accesses(loop)
        values = []
        for data in [d for d in writes if d in reads]:
            wsubs = [w for w in writes[data].values() if self._varies_with(w, ivar)]
            rsubs = [r for r in reads[data].values() if self._varies_with(r, ivar)]
            for wsub in wsubs:
                for rsub in rsubs:
                    if len(wsub) != len(rsub):
                        continue
                    for x in self.solve_index_crossover(wsub, rsub, ivar):
                        # Recorded in EMIT spelling: the point ends up as text in the segment bounds
                        # (:meth:`_split_loop_at`), and a subset's assumption-tagged symbols are a
                        # different sympy identity from what that text parses back to -- two spellings
                        # of one point neither dedup here nor cancel in the range proofs.
                        x = symbolic.pystr_to_symbolic(str(x))
                        if symbolic.free_symbol_like(x, ivar) is None and x not in values:
                            values.append(x)
        return values

    def solve_index_crossover(self, wsub, rsub, ivar):
        """The iterations bracketing the crossover of a moving write index and a moving read index
        -- ``floor`` and ``ceil`` of the ``x`` solving ``write(x) == read(x)`` -- or ``()`` when
        there is no such point.

        Every non-loop-var dimension must MATCH (else the two accesses never alias at all) and the
        moving dimension must be affine in the loop variable on both sides. Only the DIFFERENCE of
        the two slopes has to be a concrete integer: it is the crossover's denominator, and a
        symbolic offset in either index is fine. Equal slopes give no crossover -- the dependence
        keeps one direction for the whole run and there is nothing to carve -- so they return ``()``
        and a plain carried recurrence (``a[i] = a[i-1]``) is correctly declined here.

        BOTH the floor and the ceil are returned because which of the two leaves both sides
        provably disjoint depends on the parity of the trip count, and the caller MEASURES rather
        than guesses. Both are spelled ``int_floor`` (``ceil(a, b) == int_floor(a + b - 1, b)``) so
        no bare rational reaches the C printer, which distributes such an ``Add`` and truncates each
        term on its own -- a split point that would then disagree with the one just proven safe.
        """
        sol = None
        for (wb, we, _ws), (rb, re_, _rs) in zip(wsub.ndrange(), rsub.ndrange()):
            w = _as_symbolic(wb)
            r = _as_symbolic(rb)
            if not _is_zero(as_expr(_as_symbolic(we)) - as_expr(w)) or not _is_zero(
                as_expr(_as_symbolic(re_)) - as_expr(r)
            ):
                return ()  # a multi-element range in this dim is not a clean point access
            # Each side's OWN spelling of the loop variable: a differently-assumed instance is a
            # different sympy symbol, against which ``coeff`` silently answers 0.
            iw = symbolic.free_symbol_like(w, ivar)
            ir = symbolic.free_symbol_like(r, ivar)
            if iw is None and ir is None:
                if not _is_zero(as_expr(w) - as_expr(r)):
                    return ()  # loop-invariant dimension that does not match -> never aliases
                continue
            if iw is None:
                iw = ivar  # absent from this side: ``coeff`` correctly yields 0 for any spelling
            if ir is None:
                ir = ivar
            aw, ar = as_expr(w).coeff(iw, 1), as_expr(r).coeff(ir, 1)
            bw, br = symbolic.simplify(w - aw * iw), symbolic.simplify(r - ar * ir)
            if any(symbolic.free_symbol_like(t, ivar) is not None for t in (aw, ar, bw, br)):
                return ()  # not affine in the loop variable
            den, num = symbolic.simplify(required(aw) - ar), br - bw
            if not as_basic(den).is_Integer or den == 0:
                return ()  # equal (or non-integer) slopes -> no integer crossover to split at
            if den < 0:
                den, num = -den, -num
            if sol is not None and not _is_zero(num * sol[1] - sol[0] * den):
                return ()  # dimensions disagree on where the crossover is
            sol = (num, int(as_expr(den)))
        if sol is None:
            return ()
        num, den = sol
        return (symbolic.int_floor(num, den), symbolic.int_floor(num + den - 1, den))

    def _broadcast_conflict_split_points(self, loop: LoopRegion):
        """Iteration values ``x`` where a loop-invariant *broadcast read* collides
        with a per-iteration *write* to the same array.

        The body reads ``A[c]`` at a loop-invariant (constant) index ``c`` and also
        writes ``A[f(i)]`` at a loop-variable-dependent index; the single iteration
        ``x`` solving ``f(x) == c`` is the sole producer of the element every other
        iteration reads. It is NOT an ``if i == x`` guard, so
        :meth:`_equality_guard_values` misses it -- but the same index-set split
        unblocks it: ``[start, x-1]`` reads the original ``A[c]``, ``{x}`` writes it,
        ``[x+1, end]`` reads the new value, which is exactly the sequential order, and
        the two range segments become conflict-free parallel maps (TSVC s1113
        ``a[i] = a[N//2] + b[i]``).

        Returns loop-invariant split values (``!=`` the loop variable). Liberal by
        design: :meth:`_best_split_for` probes each candidate and keeps only one that
        raises the mappable-loop count, so a non-helping candidate is harmless.
        """
        ivar = symbolic.pystr_to_symbolic(loop.loop_variable)
        reads, writes = self.point_accesses(loop)
        values = []
        for data in [d for d in writes if d in reads]:
            # Only a write whose index VARIES with the loop variable can collide: the solve below
            # never assigns a solution off a loop-invariant write dimension, so such a write can
            # only return ``None`` -- filter it out here instead of paying a solve per read.
            wsubs = [w for w in writes[data].values() if self._varies_with(w, ivar)]
            if not wsubs:
                continue
            for rsub in reads[data].values():
                # A broadcast read touches no dimension that varies with the loop var.
                if self._varies_with(rsub, ivar):
                    continue
                for wsub in wsubs:
                    if len(wsub) != len(rsub):
                        continue
                    x = self._solve_write_eq_read(wsub, rsub, ivar)
                    if x is None:
                        continue
                    x = symbolic.pystr_to_symbolic(str(x))  # emit spelling, see direction_flip_split_points
                    if symbolic.free_symbol_like(x, ivar) is None and x not in values:
                        values.append(x)
        return values

    @staticmethod
    def _varies_with(sub, ivar) -> bool:
        """Whether any dimension of ``sub`` STARTS at an index depending on ``ivar``.

        By NAME: a subset built through arithmetic carries the loop variable with whatever assumptions
        the SDFG's symbols were rebuilt with, which is a different sympy symbol from the pass's own."""
        return any(symbolic.free_symbol_like(_as_symbolic(b), ivar) is not None for (b, _e, _s) in sub.ndrange())

    def _solve_write_eq_read(self, wsub, rsub, ivar):
        """Solve ``write_index(i) == read_const`` for the single ``i`` at which the
        per-iteration write hits the broadcast-read element, or ``None`` if there is
        no clean affine solution. Every non-loop-var dimension must already match
        (else the write never touches the read element); the one loop-var dimension
        must be affine ``a*i + b`` with ``|a| == 1`` (so the solution is an exact
        integer). Single-point accesses only."""
        sol = None
        for (wb, we, _ws), (rb, re_, _rs) in zip(wsub.ndrange(), rsub.ndrange()):
            w = _as_symbolic(wb)
            r = _as_symbolic(rb)
            if not _is_zero(as_expr(_as_symbolic(we)) - as_expr(w)):
                return None  # multi-element write range in this dim -> not a clean point
            if not _is_zero(as_expr(_as_symbolic(re_)) - as_expr(r)):
                return None  # multi-element read range in this dim
            iv = symbolic.free_symbol_like(w, ivar)
            if iv is not None:
                a = as_expr(w).coeff(iv, 1)
                b = symbolic.simplify(w - a * iv)
                if symbolic.free_symbol_like(a, ivar) is not None or symbolic.free_symbol_like(b, ivar) is not None:
                    return None  # non-affine in the loop variable
                if not (required(a).is_number and _is_zero(required(a) * a - 1)):
                    return None  # |a| != 1 -> solution may be non-integer
                xi = symbolic.simplify((r - b) / a)
                if sol is not None and not _is_zero(xi - sol):
                    return None  # inconsistent solution across dimensions
                sol = xi
            elif not _is_zero(as_expr(w) - as_expr(r)):
                return None  # non-loop-var dimension does not match -> no collision
        return sol

    def _split_loop_at(
        self,
        sdfg: SDFG,
        loop: LoopRegion,
        x,
        middle_singleton: bool = True,
        clamp: frozenset[str] = frozenset(),
        reuse_loop: bool = False,
        freshen: bool = True,
    ) -> list[LoopRegion]:
        """Index-set-split ``loop`` at iteration ``x`` into range segments, each a
        clone of the body wired in sequence in place of the loop. Unit stride only;
        returns the segments, in order (empty if it did not split).

        With ``middle_singleton=True`` (the default) the split carves out the single
        iteration ``x``: [start, x-1] + {x} + [x+1, end], for peeling a special-case
        iteration out of a range. A boundary ``x`` drops the side that would be empty
        (``x == start`` emits only {x} + [x+1, end]; ``x == end`` only [start, x-1] +
        {x}). The enclosing-range-aware ``LiftTrivialIf`` (run by
        :meth:`_clean_peeled_remainder` afterwards) then resolves the ``if i == x``
        guard per segment: a contradiction in the range segments, a tautology in the
        single middle iteration.

        With ``middle_singleton=False`` the split is the two halves [start, x-1] +
        [x, end] (``x`` joins the second half), for a band-boundary split where each
        half's wrap-around modulo folds to a different affine index -- the symbolic
        modular split ``a[(i + K) % N]`` at ``x = N - K``. A no-op ``x == start``
        (whole loop is the second half) returns ``False`` without splitting.

        CONTRACT: the segments regroup the SAME iterations only while ``start <= x <= end``. An
        ``x`` outside the range would invent iterations the loop never ran (the middle at ``i = x``)
        or run past its end (``before``'s ``i < x`` REPLACES the original bound), so a caller that
        cannot prove the range membership must discharge it one of two ways -- see
        :meth:`_split_sides_needing_clamp`, which names the sides that need it:

        - ``clamp`` the named side's own bound, the way the middle singleton is already clamped
          (``before`` becomes ``i < min(x, end + 1)``, ``after`` starts at ``max(x, start)``). The
          split is then TOTAL for any ``x`` and needs no branch at all. Costs a ``min`` / ``max``
          in the segment's bound, which ``LoopToMap`` maps as readily as a bare one.
        - guard the whole split with the membership relation and keep the original loop as the
          fallback -- :meth:`_split_range_relations` plus :meth:`_specialize_index_set_split`.
          Keeps the bounds bare, at the price of a second copy of the nest that never parallelizes.

        ``reuse_loop`` makes ``loop`` itself the last segment instead of a clone, saving one deepcopy of the
        nest. Only for a throwaway candidate graph: the loop object stays live, so a caller that later visits
        its snapshot of loops (the real split in :meth:`apply_pass`) would find it still in the graph.

        ``freshen`` names every segment but the last, and the loops nested in them, apart (see
        :func:`~dace.transformation.passes.unique_loop_iterators.freshen_copied_loops`). A throwaway candidate skips
        it: ``LoopToMap`` sees a later segment rebinding the iterator, and the count probes only the segments."""
        import copy

        from dace.properties import CodeBlock
        from dace.sdfg.sdfg import InterstateEdge
        from dace.transformation.passes.unique_loop_iterators import freshen_copied_loops

        plan = self._split_plan(sdfg, loop, x, middle_singleton, clamp)
        if not plan:
            return []
        parent = loop.parent_graph
        # Whether the loop is its region's entry, asked BEFORE the first clone joins ``parent``: a
        # clone lands disconnected, so from then on the region has several source blocks and
        # ``start_block`` refuses to guess between them unless an entry was pinned at construction
        # (a region whose entry is merely the unique source has none). The chain head then inherits
        # the role via ``is_start_block`` below, so the region is never momentarily entry-less.
        is_start = parent.start_block is loop

        chain: list[LoopRegion] = []
        in_edges = list(parent.in_edges(loop))
        out_edges = list(parent.out_edges(loop))

        def clone_segment(last: bool = False) -> LoopRegion:
            label = _unique_block_label(sdfg, loop.label)
            if last and reuse_loop:
                # The last segment IS the loop: every earlier clone is already taken, so copying it once
                # more only to delete the original is a whole-nest deepcopy for nothing. Removed and
                # re-added, it lands where that last clone would, with the edges re-attached below.
                parent.remove_node(loop)
                seg = loop
            else:
                seg = copy.deepcopy(loop)
            seg.label = label
            # Registers the clone so the next unique-label query sees it, and marks the head of the
            # chain as the region entry when the loop it replaces was one.
            parent.add_node(seg, is_start_block=is_start and not chain)
            return seg

        for index, (init, condition, _singleton) in enumerate(plan):
            segment = clone_segment(last=index == len(plan) - 1)
            if init is not None:
                segment.init_statement = CodeBlock(init)
            if condition is not None:
                segment.loop_condition = CodeBlock(condition)
            chain.append(segment)

        # A reused loop took its own edges with it; otherwise each edge moves over before the loop goes.
        for ie in in_edges:
            parent.add_edge(ie.src, chain[0], ie.data)
            if not reuse_loop:
                parent.remove_edge(ie)
        for prev, nxt in zip(chain, chain[1:]):
            parent.add_edge(prev, nxt, InterstateEdge())
        for oe in out_edges:
            parent.add_edge(chain[-1], oe.dst, oe.data)
            if not reuse_loop:
                parent.remove_edge(oe)
        if not reuse_loop:
            parent.remove_node(loop)
        # Every segment but the last is a copy whose iterators the last one still holds: renamed here, the split
        # leaves nothing for ``UniqueLoopIterators`` to do (the last keeps the names a read after the loop sees).
        if freshen:
            freshen_copied_loops(sdfg, chain[:-1])
        return chain

    def _split_plan(
        self, sdfg: SDFG, loop: LoopRegion, x, middle_singleton: bool = True, clamp: frozenset[str] = frozenset()
    ) -> list[tuple[str | None, str | None, bool]]:
        """The segments :meth:`_split_loop_at` carves ``loop`` into at ``x``, in order, without carving them.

        Each is ``(init, condition, singleton)``: the init statement and the loop condition the segment
        replaces ``loop``'s own with (``None`` keeps the loop's), and whether it is the middle singleton
        ``{x}``. Empty when the split is refused: a break, a non-unit stride, unreadable bounds, an ``x``
        provably outside the range, or a two-way split whose first half would be empty. The split search
        probes these headers on ``loop`` itself (:meth:`_mappable_segments`), so the segments it scores
        are the ones the split it picks then builds."""
        from dace.transformation.passes.analysis import loop_analysis

        # A break leaves only its own segment, and every segment after it would still run.
        if any(isinstance(block, BreakBlock) for block in loop_analysis.loop_jumps(loop)):
            return []
        stride = loop_analysis.get_loop_stride(loop)
        start = loop_analysis.get_init_assignment(loop)
        end = loop_analysis.get_loop_end(loop)
        try:
            if stride is None or int(symbolic.evaluate(stride, sdfg.constants)) != 1:
                return []
        except (TypeError, ValueError):
            return []
        if start is None or end is None:
            return []
        # An ``x`` provably outside [start, end] regroups nothing: the middle singleton would
        # fabricate an iteration the loop never runs (the CONTRACT above; cloudsc's boundary guard
        # at ``x == end + 1`` produced a phantom ``{klev}`` iteration reading past the array).
        # Equalize first -- ``x`` and a bound can hold two same-named symbol instances whose
        # difference never cancels. Undecidable stays split: the caller's relations guard covers it.
        beyond = symbolic.simplify(symbolic.equalize_symbol(x - end))
        below = symbolic.simplify(symbolic.equalize_symbol(start - x))
        if any(gap.is_number and gap > 0 for gap in (beyond, below)):
            return []
        if not (beyond.is_number and below.is_number):
            facts = SymbolResolver().facts_at(loop.parent_graph)
            positive = symbolic.Predicate.POSITIVE
            if any(
                symbolic.ask(symbolic.predicate_relation(positive, gap), facts) is symbolic.Truth.TRUE
                for gap in (beyond, below)
            ):
                return []
        ivar = loop.loop_variable
        # Drop a range segment that is provably empty at a boundary split point.
        want_before = symbolic.simplify(x - start) != 0  # x != start -> [start, x-1] is non-empty
        want_after = symbolic.simplify(x - end) != 0  # x != end   -> [x+1, end] is non-empty
        if not middle_singleton and not want_before:
            return []  # [x, end] would be the whole loop -> nothing to split

        plan: list[tuple[str | None, str | None, bool]] = []
        if want_before:
            # [start, x-1]; clamped to ``end + 1`` where ``x <= end`` is not provable, so an ``x``
            # past the end makes this segment exactly the original loop instead of overrunning it.
            hi = f"min(({x}), ({end}) + 1)" if "before" in clamp else f"({x})"
            plan.append((None, f"{ivar} < {hi}", False))
        if middle_singleton:
            # {x} intersected with [start, end]: at most a single iteration. Clamped to the range, so
            # an out-of-range ``x`` runs nothing here rather than an iteration the loop never had.
            # Nobody maps a singleton, so the min/max costs no parallelism -- unlike the range
            # segments, whose bounds must stay bare for ``LoopToMap`` and are guarded by
            # :meth:`_split_range_relations` instead.
            plan.append((f"{ivar} = max(({x}), ({start}))", f"{ivar} < min(({x}), ({end})) + 1", True))
            if want_after:
                lo = f"max(({x}) + 1, ({start}))" if "after" in clamp else f"({x}) + 1"
                plan.append((f"{ivar} = {lo}", None, False))  # [x+1, end], original condition
        else:
            lo = f"max(({x}), ({start}))" if "after" in clamp else f"({x})"
            plan.append((f"{ivar} = {lo}", None, False))  # [x, end]: x joins the second half, original condition
        return plan

    def _split_range_relations(self, loop: LoopRegion, x):
        """The range-membership relations an index-set split at ``x`` needs for ``loop`` but cannot
        prove -- the missing half of :meth:`_split_loop_at`'s contract, for
        :meth:`_specialize_index_set_split` to emit as the ``if cond: par else: seq`` guard.

        A split point is only known to be loop-INVARIANT: a free ``K`` in ``if i == K``, or a
        ``N // 2`` broadcast point against a symbolic ``N``, says nothing about where it lands
        relative to the bounds. Only the two RANGE segments need guarding, and only in the one
        direction each can run away in (the middle singleton is clamped in
        :meth:`_split_loop_at`, and either range segment is simply empty in its other direction):

        - ``before`` = [start, x-1], emitted as ``i < x``, REPLACES the original end bound -- it
          overruns only when it runs an iteration ABOVE ``end``, i.e. when ``x - 1 > end``. Safe for
          ``x <= end + 1`` (at ``x == end + 1`` ``before`` is exactly the whole loop and the middle
          singleton and ``after`` are empty). Proven against that true bound; the emitted fallback
          guard stays the conservative ``x <= end`` (stricter, so always safe) when it is not proven.
        - ``after`` = [x+1, end], entered at ``i = x + 1`` -- an ``x < start`` re-runs the
          iterations below the start. Needs ``start <= x``.

        Empty means every needed side is provable and the split applies unconditionally (the
        boundary ``x == start`` of a front conflict emits no ``before`` at all, so nothing is left
        to prove). ``None`` means the bounds are unreadable and the caller must not split."""
        import sympy

        from dace.transformation.passes.analysis import loop_analysis

        sides = self._split_sides_needing_clamp(loop, x)
        if sides is None:
            return None  # bounds unreadable -> membership cannot even be stated
        start = loop_analysis.get_init_assignment(loop)
        end = loop_analysis.get_loop_end(loop)
        relations = set()
        if "before" in sides:
            relations.add(sympy.LessThan(x, end))  # a `before` segment exists -> it must not overrun
        if "after" in sides:
            relations.add(sympy.LessThan(start, x))  # an `after` segment exists -> it must not underrun
        return frozenset(relations)

    def _split_sides_needing_clamp(self, loop: LoopRegion, x) -> frozenset[str] | None:
        """Which range segments of a split at ``x`` are not PROVABLY inside ``loop``'s bounds.

        The one predicate behind both ways of discharging the contract of :meth:`_split_loop_at`:
        clamping the segment's own bound (:meth:`_split_loop_at`'s ``clamp``), or -- for a caller
        that wants the bound left bare -- guarding the whole split with the membership relation
        (:meth:`_split_range_relations`). ``None`` when the bounds are unreadable."""
        from dace.transformation.passes.analysis import loop_analysis

        start = loop_analysis.get_init_assignment(loop)
        end = loop_analysis.get_loop_end(loop)
        if start is None or end is None:
            return None
        sides = set()
        if symbolic.simplify(x - start) != 0 and not self._nonneg_in_loop(loop, end + 1 - x):
            sides.add("before")
        if symbolic.simplify(x - end) != 0 and not self._nonneg_in_loop(loop, x - start):
            sides.add("after")
        return frozenset(sides)

    def _nonneg_in_loop(self, loop: LoopRegion, expr) -> bool:
        """Whether ``expr >= 0`` holds, unconditionally (:meth:`_provably_nonneg`) or from the
        nonnegative-symbol contract and floor/ceil bounds (:meth:`provably_nonneg_symbolic`, the ``x =
        int_floor(N, 2)`` split points). A large trip count is not assumed: a split point ``N - 3`` lies below
        the start of a loop that runs once, and ``[x + 1, end]`` would then run an iteration the loop never had."""
        if self._provably_nonneg(expr):
            return True
        return self.provably_nonneg_symbolic(expr, SymbolResolver().facts_at(loop.parent_graph))

    def _specialize_index_set_split(
        self, sdfg: SDFG, loop: LoopRegion, x, relations, middle_singleton: bool = True, guarded: bool = False
    ) -> None:
        """Replace ``loop`` with the index-set split at ``x``, in place.

        The split regroups the same iterations only inside the range (see :meth:`_split_loop_at`),
        and a loop-invariant ``x`` need not land there. Each side that cannot be proven in range is
        CLAMPED to the loop's own bound by default, which makes the split total for any ``x`` -- an
        ``x`` past the end leaves the whole loop in the ``before`` segment, an ``x`` below the start
        leaves it in the ``after`` one, and neither invents an iteration. Clamping costs nothing at
        runtime: no branch, and one copy of the nest.

        ``guarded`` picks the other emission -- ``if relations { split with BARE bounds } else
        { original loop }`` -- which :meth:`_best_split_for` asks for only when it has PROBED that
        the bare bounds unlock strictly more maps. They can, because the clamp writes ``x`` into the
        segment's own bound (``Min(x, end + 1)``) and the dependence test the split exists to
        unblock then has to see through that ``Min`` to conclude ``x`` is outside the segment.
        Otherwise clamping wins: the guarded form leaves a second, never-parallelized copy of the
        nest in the else branch, which on the hybrid sparse kernel doubled the residual sequential
        loops."""
        sides = self._split_sides_needing_clamp(loop, x)
        if sides is None:
            return
        if not guarded or not relations:
            if self._split_loop_at(sdfg, loop, x, middle_singleton=middle_singleton, clamp=sides):
                self._clean_peeled_remainder(sdfg)
            return
        # Avoid an import loop: loop_specialization imports this module's peeling helpers.
        from dace.transformation.passes.loop_specialization import specialize_loop_under_condition

        # A ``CodeBlock`` condition is PYTHON (``and``, not ``&&``), and the relation is rendered by
        # sympy's own printer -- not ``sym2cpp``, whose C ``/`` would turn an ``N // 2`` split point
        # into a true division. ``int_floor`` and friends round-trip through ``pystr_to_symbolic``.
        condition = " and ".join(f"({r})" for r in sorted(relations, key=str))

        def parallelize(par_loop, par_region, _owner):
            if self._split_loop_at(sdfg, par_loop, x, middle_singleton=middle_singleton):
                self._clean_peeled_remainder(par_region)

        specialize_loop_under_condition(loop, condition, parallelize, sdfg)

    def _best_split_for(self, loop: LoopRegion, sdfg: SDFG):
        """``(x, middle_singleton, guarded)`` for the index-set split that unblocks the most maps
        for ``loop``, or ``None`` if splitting does not help or the loop already maps.

        Analyze first, transform only the winner: every candidate's segments are probed on ``loop``
        itself (:meth:`_mappable_segments`), which is restored after each probe, so the search
        copies nothing and leaves the graph as it found it.

        The mode travels with the point because the two candidate families want different splits: a
        guard true for ONE iteration wants that iteration carved out (``middle_singleton``), a guard
        true over a RUN wants the two-way split that keeps the run whole."""
        from dace.transformation.interstate.loop_to_map import loop_varying_symbols
        from dace.transformation.passes.parallelization.parallelize_loops import ParallelizeLoops

        # Cheap structural gate FIRST: a loop with no ``if i == x`` equality guard and no
        # broadcast-conflict split point has no split candidate, so a split can never unblock it --
        # skip the can_be_applied probe AND the segment probes (behaviour-identical: both paths
        # return None here). On a stencil like channel_flow this drops the whole split search to a
        # cheap syntactic scan instead of a per-loop can_be_applied probe.
        candidates = self._equality_guard_values(loop)
        for x in self._broadcast_conflict_split_points(loop):
            if x not in candidates:
                candidates.append(x)
        for x in self.direction_flip_split_points(loop):
            if x not in candidates:
                candidates.append(x)
        two_way = {x for x in self.range_guard_split_points(loop) if x not in candidates}
        candidates += sorted(two_way, key=str)
        # A split point is baked into ``loop``'s segment bounds (see :meth:`_split_loop_at`), which
        # re-read it every iteration, so it must hold one value for the whole loop. Drop any candidate
        # naming a symbol that changes while the loop runs: an inner iterator (durbin's ``y[k] ==
        # y[i]`` solves to ``x = i``, which dangles once ``UniqueLoopIterators`` renames the inner
        # loop) or a symbol the body assigns (cegterg's ``vc[:, j] = vc[:, idx]`` with ``idx =
        # unconv[j]`` solves to ``x = idx``, and the segments then skip or repeat iterations).
        varying = loop_varying_symbols(loop)
        candidates = [x for x in candidates if varying.isdisjoint(str(s) for s in x.free_symbols)]
        if not candidates or sum(1 for _ in loop.all_control_flow_blocks(recursive=True)) > SPLIT_SEARCH_MAX_BLOCKS:
            return None
        try:
            if ParallelizeLoops().accepts(loop):
                return None
        except Exception:
            pass
        # The loop itself maps nothing (just probed), so a candidate wins with one mappable segment and a later one
        # only by mapping strictly more: the first candidate reaching a count keeps it.
        best_count, best = 0, None
        # Each probe resolves the facts of the SDFG for every guard it decides; shared until a probe edits a branch.
        with memoize_facts(sdfg):
            for x in candidates:
                singleton = x not in two_way
                clamp = self._split_sides_needing_clamp(loop, x) or frozenset()
                # Probe the clamped form first; if it needs a clamp, probe the BARE-bound form too.
                # Clamping writes the split point into the segment's own bound (``Min(x, end + 1)``),
                # and the dependence test that the split exists to unblock then has to see ``x`` is
                # outside ``[start, Min(x, end + 1) - 1]`` -- true, but not through the ``Min``. When
                # the bare bound unlocks strictly more maps, the guarded emission is worth its
                # sequential fallback; when it unlocks the same, clamping is free and keeps the
                # fallback copy out (measured: the fallback doubled hybrid_sparse's residual loops).
                for guarded in (False, True) if clamp else (False,):
                    mappable = self._mappable_segments(
                        sdfg, loop, x, singleton, frozenset() if guarded else clamp, best_count
                    )
                    if mappable > best_count:
                        best_count, best = mappable, (x, singleton, guarded)
        return best

    def _mappable_segments(
        self, sdfg: SDFG, loop: LoopRegion, x, middle_singleton: bool, clamp: frozenset[str], to_beat: int = 0
    ) -> int:
        """How many range segments of the index-set split of ``loop`` at ``x`` ``LoopToMap`` could parallelize.

        Nothing is built. Each segment :meth:`_split_plan` describes is probed on ``loop`` ITSELF, under that
        segment's header and as the cleanup after a real split leaves its body (:meth:`_probe_segment`), and
        ``loop`` is restored after every probe. The middle singleton is not scored: it is DOALL by construction,
        with no dependence proven about it, and counting it would score a split that only ADDS a residual
        sequential loop as a win. Neither is a range segment that provably runs at most once, for the same reason.

        :param to_beat: The count the caller already holds; a split with no more range segments than that
                        cannot exceed it and is not probed (0 is returned).
        :returns: The number of range segments that map; 0 when the split is refused.
        """
        ranges = [
            (init, condition)
            for init, condition, singleton in self._split_plan(sdfg, loop, x, middle_singleton, clamp)
            if not singleton
        ]
        if len(ranges) <= to_beat:
            return 0
        return sum(1 for init, condition in ranges if self._probe_segment(sdfg, loop, init, condition))

    def _probe_segment(self, sdfg: SDFG, loop: LoopRegion, init: str | None, condition: str | None) -> bool:
        """Whether ``LoopToMap`` could parallelize ``loop`` as the segment with ``init`` / ``condition`` for its init
        statement and loop condition (``None`` keeps the loop's), after the cleanup a split runs on a segment
        (:meth:`_as_segment`). A segment that provably runs at most once is not parallelism and scores ``False``.

        A verdict only CHOOSES a split. The split itself and ``LoopToMap`` after it re-check everything on the
        transformed graph, so a wrong verdict costs a missed or a pointless split, never a miscompile."""
        from dace.transformation.passes.analysis import loop_analysis
        from dace.transformation.passes.parallelization.parallelize_loops import ParallelizeLoops

        try:
            with self._as_segment(loop, init, condition) as clean:
                if loop_analysis.loop_provably_at_most_one_iteration(loop):
                    return False
                clean()
                return ParallelizeLoops().accepts(loop)
        except Exception:
            return False

    @contextlib.contextmanager
    def _as_segment(
        self, loop: LoopRegion, init: str | None, condition: str | None
    ) -> Iterator[Callable[[set | None], None]]:
        """Let ``loop`` stand for one segment of a split or a peel, with nothing copied, for the ``with`` block.

        ``loop``'s header is swapped to the segment's (``init`` / ``condition``, ``None`` keeps the loop's own). The
        block receives ``clean(collect=None)``, which runs the cleanup a real split or peel runs on the segment: the
        guards the range-aware ``LiftTrivialIf`` would resolve over that range are resolved in place
        (:meth:`_lift_trivial_ifs_virtually`), and the modulo subsets the range makes affine are folded
        (:meth:`_rewrite_modulo_over_range`, which adds the ``offset < modulus`` relations a fold leans on to
        ``collect``). Every edit keeps what it replaced (the header ``CodeBlock`` objects, the branch entries, the
        subset ranges) and puts it back when the block exits, whether it returned or raised."""
        from dace.properties import CodeBlock

        header = (loop.init_statement, loop.loop_condition)
        branches: dict[ConditionalBlock, list] = {}
        subsets: list[tuple[Any, list, list]] = []

        def clean(collect: set | None = None) -> None:
            self._lift_trivial_ifs_virtually(loop, branches)
            self._rewrite_modulo_over_range(loop, collect, saved=subsets)

        try:
            if init is not None:
                loop.init_statement = CodeBlock(init)
            if condition is not None:
                loop.loop_condition = CodeBlock(condition)
            yield clean
        finally:
            # In reverse: a range listed twice (one subset shared by two memlets) ends at its first, original value.
            for subset, ranges, tile_sizes in reversed(subsets):
                subset.ranges[:] = ranges
                subset.tile_sizes[:] = tile_sizes
            for cfb, entries in branches.items():
                cfb.branches[:] = entries
            loop.init_statement, loop.loop_condition = header
            if branches:
                forget_all_facts(loop)  # the restored branches hold their interstate assignments again

    @staticmethod
    def _lift_trivial_ifs_virtually(loop: LoopRegion, saved: dict[ConditionalBlock, list]) -> None:
        """Resolve, in place and reversibly, the conditionals in ``loop`` that ``LiftTrivialIf`` would collapse.

        The decisions are ``LiftTrivialIf``'s own (:meth:`~dace.transformation.passes.lift_trivial_if.LiftTrivialIf.
        dead_branch`, :meth:`~dace.transformation.passes.lift_trivial_if.LiftTrivialIf.taken_branch`), which read
        the ranges of the enclosing loops from the graph, so they see the header the caller swapped in. Where the pass
        would move a branch up into the parent region, the branch list of the conditional becomes that one branch with
        no condition (it always runs, and a must-write analysis sees it as exhaustive), or no branch at all when
        nothing runs. Dropped branches leave the walk, so a guard nested in a lifted branch is decided in a later sweep,
        as the pass's fixpoint decides it after the lift.

        :param saved: Receives, per conditional edited, its original branch entries (the very objects), for the caller
                      to put back with ``cfb.branches[:] = entries``.
        """
        from dace.transformation.passes.lift_trivial_if import LiftTrivialIf

        lift = LiftTrivialIf()
        resolved: set[ConditionalBlock] = set()
        changed = True
        while changed:
            changed = False
            for cfb in [b for b in loop.all_control_flow_blocks(recursive=True) if isinstance(b, ConditionalBlock)]:
                if cfb in resolved:
                    continue
                entries = cfb.branches
                # Recorded before the first edit, so a verdict that raises part-way leaves nothing unrecorded.
                original = list(entries)
                index = 0
                while len(entries) > 2 and index < len(entries):
                    if lift.dead_branch(entries[index][0], cfb):
                        saved.setdefault(cfb, original)
                        del entries[index]
                        forget_all_facts(loop)  # the branch may have held interstate assignments
                        changed = True
                    else:
                        index += 1
                decided, taken = lift.taken_branch(cfb)
                if decided:
                    saved.setdefault(cfb, original)
                    entries[:] = [] if taken is None else [(None, taken)]
                    forget_all_facts(loop)
                    resolved.add(cfb)
                    changed = True

    def _prune_dead_loop_branches(self, sdfg: SDFG):
        """Collapse the boundary guards a peel leaves in the remainder loop body so
        what is left is clean affine code LoopToMap can map.

        Delegates to the iteration-range-aware :class:`LiftTrivialIf`: a guard that
        is false over the whole remainder range (``if i == N-1`` once the remainder
        is ``[0, N-2]``, the ``i == 0`` / ``i == 1`` arms of an if/elif chain peeled
        off the front) is a contradiction whose branch is dropped, and the surviving
        always-true guard (the if/elif's else body, lowered to ``if not(i==0): ...``)
        is a tautology that gets lifted up. The frontend lowers an if/elif chain to
        *nested* conditionals, and one ``LiftTrivialIf`` pass collapses one nesting
        level (lifting the outer guard exposes the inner one), so it is run to a
        fixpoint -- the conditional count strictly decreases, so this terminates --
        and ``EmptyStateElimination`` then tidies the empty boundary states a lift
        leaves behind."""
        from dace.transformation.passes.canonicalize.empty_state_elimination import EmptyStateElimination
        from dace.transformation.passes.lift_trivial_if import LiftTrivialIf

        def num_conditionals() -> int:
            return sum(1 for b in sdfg.all_control_flow_blocks() if isinstance(b, ConditionalBlock))

        lift = LiftTrivialIf()
        prev = num_conditionals()
        while prev > 0:
            lift.apply_pass(sdfg, {})
            cur = num_conditionals()
            if cur >= prev:
                break  # no further trivial conditional to collapse
            prev = cur
        EmptyStateElimination().apply_pass(sdfg, {})

    def _clean_peeled_remainder(self, sdfg: SDFG, collect: set | None = None):
        """Post-peel cleanup so the remainder body is affine and mappable: collapse
        the now-dead boundary guards (:meth:`_prune_dead_loop_branches`) and rewrite
        the modulo subsets the peel/split made affine over the shortened range
        (:meth:`_rewrite_modulo_over_range`). When ``collect`` is given, the
        ``offset < modulus`` relations a fold relied on are added to it -- the
        symbolic-split search uses that set as the ``if cond: par else: seq`` branch
        condition (a constant / no-offset fold contributes nothing)."""
        self._prune_dead_loop_branches(sdfg)
        self._rewrite_modulo_over_range(sdfg, collect)

    @staticmethod
    def _provably_nonneg(x) -> bool:
        """Whether ``x`` is provably ``>= 0`` -- a concrete non-negative number once
        simplified (the deciding differences of a range bound reduce to numbers)."""
        s = symbolic.simplify(x)
        return as_basic(s).is_number and s >= 0

    @staticmethod
    def provably_nonneg_symbolic(x, facts: symbolic.Facts) -> bool:
        """Whether ``x`` is provably ``>= 0`` under ``facts`` (around the loop), which carry the
        canonicalization contract that the symbols are nonnegative -- the symbolic superset of
        :meth:`_provably_nonneg`, which only decides concrete numbers.

        This discharges the range-membership relations of an index-set split whose split point is
        a floor/ceil of a nonnegative loop bound -- the archetype being the ``a[N // 2]`` broadcast
        conflict of ``s1113``, split at ``x = int_floor(N, 2)``. Both membership sides
        (``0 <= int_floor(N, 2)`` and ``int_floor(N, 2) <= N``) hold for all ``N >= 0``, so the
        guard is redundant and the split applies unconditionally.

        The rounding relaxation itself lives in :func:`dace.symbolic.provably_nonnegative`, which
        ``subsets.Range.intersects`` also uses to decide whether a split's two halves overlap."""
        return symbolic.provably_nonnegative(x, facts)

    def _nonneg_assuming_large_modulus(self, x, m, offsets=frozenset()):
        """Prove ``x >= 0`` given the modulus ``m`` is at least ``peel_limit + 1`` and
        every symbol in ``offsets`` lies in ``[0, m - 1]``. Returns the (possibly empty)
        subset of ``offsets`` the bound *leaned on* -- i.e. the ``offset < m`` facts a
        caller must record and runtime-check -- when ``x`` is provably ``>= 0``, else
        ``None`` (so ``result is None`` means "not proven"; an empty set means "proven
        without any offset assumption").

        Peeling/splitting a symbolic loop by ``k <= peel_limit`` iterations already
        presupposes the loop runs at least ``k`` times, so when ``m`` is the trip count
        it is ``> peel_limit``. The ``offset < m`` facts model the modular-wrap contract
        that a wrap offset is smaller than the modulus (``K < N`` for ``a[(i + K) % N]``);
        offsets are ``>= 0`` unconditionally (the canonicalization nonnegative-symbol
        contract, already runtime-guarded). ``x`` must be affine in ``m`` and the offset
        symbols with numeric coefficients; the minimum is taken at ``o = 0`` for a
        non-negative coefficient and ``o = m - 1`` for a negative one (the latter is what
        needs ``o < m``), then checked at the smallest admissible ``m``."""
        import sympy

        s = symbolic.simplify(x)
        if as_basic(s).is_number:
            return frozenset() if s >= 0 else None
        if not isinstance(m, sympy.Symbol):
            return None
        # Affine decomposition in m and each offset symbol; every coefficient numeric.
        coeffs: dict[Any, Any] = {}
        rem = s
        for sym in (m, *offsets):
            c = as_expr(s).coeff(sym, 1)
            if not required(c).is_number:
                return None  # nonlinear or a cross term (e.g. m*offset) -- cannot bound
            coeffs[sym] = c
            rem = rem - c * sym
        c0 = symbolic.simplify(rem)
        if not as_basic(c0).is_number:
            return None  # a free symbol we have no bound for remains
        # Fold each offset into the worst-case (C1*m + C0): a negative coefficient is
        # worst at o = m - 1 (contributing c*m - c, and needing o < m); a non-negative
        # one at o = 0. Record exactly the offsets whose lower extreme we relied on.
        C1 = coeffs[m]
        C0 = c0
        relied = set()
        for o in offsets:
            if coeffs[o] < 0:
                C1 += coeffs[o]
                C0 -= coeffs[o]
                relied.add(o)
        if not (C1.is_number and as_basic(C0).is_number):
            return None
        if C1 < 0:
            return None  # decreasing in m -> not bounded below as m grows
        if bool(C0 + C1 * (self.peel_limit + 1) >= 0):
            return frozenset(relied | ({m} if C0 + C1 < 0 else set()))
        return None

    def _enclosing_loop_ranges(self, block) -> dict[Any, Any]:
        """``{loop_variable: (start, end)}`` for every ``LoopRegion`` enclosing
        ``block``, with inclusive bounds. Empty for a peeled iteration region (no
        enclosing loop), whose body holds a fixed, already-substituted index."""
        from dace.transformation.passes.analysis import loop_analysis

        ranges: dict[Any, Any] = {}
        graph = block.parent_graph
        seen = set()
        while graph is not None and id(graph) not in seen:
            seen.add(id(graph))
            if isinstance(graph, LoopRegion) and graph.loop_variable:
                start = loop_analysis.get_init_assignment(graph)
                end = loop_analysis.get_loop_end(graph)
                if start is not None and end is not None:
                    owner = graph.sdfg
                    scoped = enclosing_region_symbols(graph, owner.symbols)
                    scoped.update(graph.new_symbols(scoped))
                    ranges[_retyped(symbolic.pystr_to_symbolic(graph.loop_variable), owner, scoped)] = (
                        _retyped(_as_symbolic(start), owner, scoped),
                        _retyped(_as_symbolic(end), owner, scoped),
                    )
            graph = graph.parent_graph
        return ranges

    @staticmethod
    def _modulo_operands(node):
        """``(arg, m)`` if ``node`` is a modulo of two operands -- either
        ``sympy.Mod`` (the ``%`` operator) or a recognised floor-mod helper-function
        call (see :data:`_MODULO_FUNC_NAMES`) -- else ``None``. Lets the rewrite
        accept whichever spelling defines the modulo."""
        import sympy

        if isinstance(node, sympy.Mod) and len(node.args) == 2:
            return node.args[0], node.args[1]
        name = node.func.__name__ if isinstance(node, sympy.Basic) else None
        if name in _MODULO_FUNC_NAMES and len(node.args) == 2:
            return node.args[0], node.args[1]
        return None

    @staticmethod
    def _modulo_nodes(expr) -> set:
        """Every modulo subexpression of ``expr``: both the ``%`` operator
        (``sympy.Mod``) and the floor-mod helper-function spellings (see
        :data:`_MODULO_FUNC_NAMES`), so a wrap-around index is found regardless of
        which representation introduced it.

        Both spellings are collected in ONE traversal: this runs over every subset expression of
        every loop body, and a bare index expression (the overwhelming majority) holds no modulo at
        all, so the walk itself is the cost."""
        if not expr.args:
            return set()  # a bare symbol / number has no subexpression to search
        return {
            n
            for n in expr.atoms(sympy.Mod, sympy.Function)
            if isinstance(n, sympy.Mod) or n.func.__name__ in _MODULO_FUNC_NAMES
        }

    def _modulo_to_affine(self, mod, ranges: dict[Any, Any]):
        """If ``mod`` is a modulo ``arg % m`` (operator or helper function) with
        ``arg`` affine in the enclosing loop variables and provably confined to a
        single band ``[t*m, (t+1)*m - 1]`` over their ranges, return ``(arg - t*m,
        relations)`` -- the equivalent affine index (landing in ``[0, m-1]``, i.e.
        ``arg % m``) and the ``frozenset`` of ``offset < m`` relations the band
        proof leaned on (empty when none were needed); else ``None``. This makes a
        wrap-around access affine WITHOUT relying on C's truncated ``%`` (which
        would mis-handle a negative or beyond-``m`` argument): the remainder of
        ``arr[(i + k) % N]`` rewrites to ``i + k`` (band ``t = 0``), a peeled
        wrapping iteration ``Mod(N, N)`` to ``0`` (band ``t = 1``), ``Mod(-1, N)``
        to ``N - 1`` (band ``t = -1``); the far half of a symbolic-boundary split
        ``a[(i + K) % N]`` rewrites to ``i + K - N`` under the assumption ``K < N``,
        returned in ``relations`` for a caller to record and runtime-check. ``m``
        may be symbolic."""
        operands = self._modulo_operands(_unified(mod, *(b for se in ranges.values() for b in se)))
        if operands is None:
            return None
        arg, m = operands
        # Symbols in ``arg`` that are neither the modulus nor a ranged loop variable
        # are wrap OFFSETS: modelled as lying in ``[0, m - 1]`` (the modular-wrap
        # contract, ``offset < m``), which lets the band proof fold the far segment.
        # Excluded by NAME: a loop variable ``arg`` spells with different assumptions
        # survives a set difference and would then be modelled as a wrap offset --
        # assuming ``i < m`` of an iteration variable, which nothing proves or guards.
        not_offsets = {str(lv) for lv in ranges}
        not_offsets.add(str(m))
        offsets = frozenset(s for s in arg.free_symbols if str(s) not in not_offsets)
        # Reduce ``arg`` to its extremes over the enclosing loop box: affine in each
        # ranged variable, so the min/max sit at the range ends (per slope sign). A
        # peeled region has no enclosing loop, so ``arg`` is already a fixed point.
        lo = hi = arg
        for lv, (start, end) in ranges.items():
            iv = symbolic.free_symbol_like(arg, lv)
            if iv is None:
                continue
            a = as_expr(arg).coeff(iv, 1)
            rest = arg - a * iv
            if symbolic.free_symbol_like(a, lv) is not None or symbolic.free_symbol_like(rest, lv) is not None:
                return None  # not affine in this loop variable
            if self._provably_nonneg(a):
                lo, hi = lo.subs(iv, start), hi.subs(iv, end)
            elif self._provably_nonneg(-required(a)):
                lo, hi = lo.subs(iv, end), hi.subs(iv, start)
            else:
                return None  # indeterminate slope sign
        # Find the band ``t`` such that ``arg - t*m`` stays in ``[0, m-1]`` over the
        # whole range. Peeling/splitting shifts the argument by a bounded number of
        # strides, so the band index is within +/-(peel_limit + 1).
        import sympy

        # C's ``%`` agrees with the floored band only where the argument is nonnegative.
        first_band = 0 if isinstance(mod, symbolic.CMod) else -(self.peel_limit + 1)
        for t in range(first_band, self.peel_limit + 2):
            lo_relied = self._nonneg_assuming_large_modulus(lo - t * as_expr(m), m, offsets)
            if lo_relied is None:
                continue
            hi_relied = self._nonneg_assuming_large_modulus(as_expr(m) - 1 - (hi - t * as_expr(m)), m, offsets)
            if hi_relied is None:
                continue
            relied = lo_relied | hi_relied
            relations = frozenset(sympy.StrictLessThan(self.peel_limit if o == m else o, m) for o in relied)
            return arg - t * as_expr(m), relations
        return None

    def _loop_own_ranges(self, loop: LoopRegion) -> dict[Any, Any]:
        """``{loop_variable: (start, end)}`` for ``loop`` itself (inclusive), the
        single-entry range box :meth:`_modulo_to_affine` reduces a modulo argument
        over; empty if the bounds are not recoverable."""
        from dace.transformation.passes.analysis import loop_analysis

        start = loop_analysis.get_init_assignment(loop)
        end = loop_analysis.get_loop_end(loop)
        if start is None or end is None or not loop.loop_variable:
            return {}
        owner = loop.sdfg
        scoped = enclosing_region_symbols(loop, owner.symbols)
        scoped.update(loop.new_symbols(scoped))
        return {
            _retyped(symbolic.pystr_to_symbolic(loop.loop_variable), owner, scoped): (
                _retyped(_as_symbolic(start), owner, scoped),
                _retyped(_as_symbolic(end), owner, scoped),
            )
        }

    def _affine_body_modulos(self, loop: LoopRegion, ranges: dict[Any, Any] | None = None):
        """Yield ``(mod, arg, m, a, b)`` for every memlet-subset modulo ``Mod(arg,
        m)`` in ``loop``'s body whose argument ``arg = a*ivar + b`` is affine in the
        loop variable -- the only modulos a bounded peel or a band split can fold.
        Data-dependent / non-affine arguments are skipped: no bounded rewrite folds
        them. ``a`` and ``b`` may be symbolic (e.g. a symbolic stride or offset).

        ``ranges`` is ``loop``'s own range box (:meth:`_loop_own_ranges`); callers that already
        hold it pass it in, since recovering it re-reads and re-parses the loop bounds."""
        from dace import subsets

        if ranges is None:
            ranges = self._loop_own_ranges(loop)
        if not ranges:
            return
        ((ivar, _),) = ranges.items()
        for st in loop.states():
            for e in st.edges():
                if e.data is None:
                    continue
                for r in (e.data.subset, e.data.other_subset):
                    if not isinstance(r, subsets.Range):
                        continue
                    for rng in r.ranges:
                        for expr in rng:
                            if not isinstance(expr, sympy.Basic):
                                continue
                            for mod in self._modulo_nodes(expr):
                                operands = self._modulo_operands(mod)
                                if operands is None:
                                    continue
                                arg, m = operands
                                iv = symbolic.free_symbol_like(arg, ivar)
                                if iv is None:
                                    continue
                                a = as_expr(arg).coeff(iv, 1)
                                b = arg - a * iv
                                if (
                                    symbolic.free_symbol_like(a, ivar) is not None
                                    or symbolic.free_symbol_like(b, ivar) is not None
                                ):
                                    continue  # arg not affine in the loop variable
                                yield mod, arg, m, a, symbolic.simplify(b)

    def _has_wrapping_modulo(self, loop: LoopRegion) -> bool:
        """Whether ``loop``'s body holds an affine memlet-subset modulo ``Mod(arg, m)``
        whose ``arg`` spans more than one band over the loop's full range -- so it does
        *not* reduce to a single affine index there (:meth:`_modulo_to_affine` returns
        ``None``). Such a wrap reads/writes the wrong element under C's truncated ``%``
        at the boundary iteration; peeling or splitting that boundary lets the band
        fold make each segment affine and floor-correct."""
        ranges = self._loop_own_ranges(loop)
        for mod, _arg, _m, _a, _b in self._affine_body_modulos(loop, ranges):
            if self._modulo_to_affine(mod, ranges) is None:
                return True  # affine but genuinely wrapping
        return False

    def _modulo_split_points(self, loop: LoopRegion):
        """Iteration values ``x`` where an affine wrapping body modulo ``arg = a*i +
        b`` (mod ``m``) crosses a band boundary ``t*m`` over ``loop``'s range: the
        solution of ``a*x + b == t*m``, i.e. ``x = (t*m - b)/a``, for each band the
        argument might reach. These are the SYMBOLIC split points that carve a wrap
        with a symbolic boundary (``a[(i + K) % N]`` crosses at ``x = N - K``) into
        single-band affine halves -- unreachable by a bounded, constant-count peel.

        Only unit-stride arguments (``|a| == 1``) yield a candidate: then ``x`` is an
        exact integer for every ``t``. Points provably at/outside the loop range are
        dropped (their split is a no-op or leaves an empty segment); the rest are
        returned liberally -- :meth:`_best_modulo_split_for` probes each on an
        isolated copy and keeps only one whose fold actually removes the wrap, so a
        non-splitting candidate is harmless."""
        ranges = self._loop_own_ranges(loop)
        if not ranges:
            return []
        ((ivar, (start, end)),) = ranges.items()
        points = []
        for _mod, _arg, m, a, b in self._affine_body_modulos(loop, ranges):
            if not (required(a).is_number and _is_zero(required(a) * a - 1)):
                continue  # |a| != 1: the crossing is not an exact integer in general
            for t in range(-(self.peel_limit + 1), self.peel_limit + 2):
                x = symbolic.pystr_to_symbolic(str(symbolic.simplify((t * as_expr(m) - b) / a)))  # emit spelling
                if symbolic.free_symbol_like(x, ivar) is not None:
                    continue
                # Drop x at/left of the start (empty/no-op before-segment) or right of
                # the end (empty after-segment) when that is PROVABLE; keep the rest.
                if self._provably_nonneg(start - x) or self._provably_nonneg(x - end - 1):
                    continue
                if x not in points:
                    points.append(x)
        return points

    def _best_modulo_peel_for(self, loop: LoopRegion, sdfg: SDFG):
        """The smallest ``(count, direction, relations)`` peel that turns a genuinely-wrapping
        body modulo into an affine, floor-correct index for ``loop``; ``None`` if the
        loop has no such wrap or no bounded peel folds it. Unlike the index-set split
        above, this runs *even when* ``LoopToMap`` already maps the loop: a wrap-around
        read maps as-is but then emits C's truncated ``%``, computing the wrong boundary
        value, so the peel is for correctness, not to unblock a map. A peel is accepted
        as soon as it removes every wrapping modulo (so no C ``%`` survives) --
        folding the wrap to its affine, floor-correct form is value-preserving whether
        or not it also maps.

        ``relations`` is what the peel and its folds need of a symbolic loop: more iterations than it peels and
        a modulus past ``peel_limit``. A loop that may run shorter keeps its original form behind them.

        Decided by range analysis alone (:meth:`_folds_every_wrap`): each peel's remaining
        loop, and each peeled iteration whose body holds a loop, is probed on ``loop``
        itself under its own header, and nothing is peeled until the winner is known."""
        from dace.transformation.passes.analysis import loop_analysis

        if loop.pinned_sequential or not self._has_wrapping_modulo(loop):
            return None
        start = loop_analysis.get_init_assignment(loop)
        # Smallest peel first (count ascending, single-side before both) so the
        # correctness fix touches as few iterations as possible.
        for count in range(1, self.peel_limit + 1):
            for direction in ("front", "back", "both"):
                segments = self._peel_segments(loop, count, direction)
                relations: set = set()
                if segments and self._folds_every_wrap(loop, segments, relations):
                    peeled = count * len(self._peel_sides(loop, count, direction))
                    distance = _as_symbolic(loop_analysis.get_loop_end(loop)) - _as_symbolic(start)
                    trip = symbolic.simplify(distance / loop_analysis.get_loop_stride(loop) + 1)
                    # Below a single peeled iteration the loop runs nothing, so only a fold's relation needs it.
                    needs_fallback = bool(relations) or peeled > 1
                    if not self._provably_nonneg(trip - peeled):
                        relations.add(sympy.LessThan(peeled, trip))
                    return count, direction, frozenset(relations), needs_fallback
        return None

    def _peel_segments(self, loop: LoopRegion, count: int, direction: str) -> list[tuple[str | None, str | None, bool]]:
        """The segments :meth:`_peel_one_loop` would leave of ``loop``, as ``(init, condition, peeled)``: the
        remaining loop's header first (``None`` keeps the loop's own), then a single-iteration header per peeled
        iteration (``peeled``), but only when the body holds a loop -- a peeled iteration is no loop itself, so only
        the loops in its body can keep a wrapping modulo. Empty when the peel would not apply.

        A peel side whose header :class:`~dace.transformation.interstate.loop_peeling.LoopPeeling` cannot derive is
        skipped, as :meth:`_peel_one_loop` skips a side that raises."""
        from dace.transformation.interstate.loop_peeling import LoopPeeling

        sides = self._peel_sides(loop, count, direction)
        init = condition = None
        values = []
        for begin in sides:
            peeling = LoopPeeling()
            peeling.count = count
            peeling.begin = begin
            try:
                iterations, side_init, side_condition = peeling.peel_plan(loop, loop.sdfg)
            except Exception:
                continue
            values.extend(value for _, value in iterations)
            init = side_init if side_init is not None else init
            condition = side_condition if side_condition is not None else condition
        if not values:
            return []
        segments: list[tuple[str | None, str | None, bool]] = [(init, condition, False)]
        if any(region is not loop for region in _loops_in(loop)):
            ivar = loop.loop_variable
            segments.extend((f"{ivar} = {value}", f"{ivar} <= {value}", True) for value in values)
        return segments

    def _folds_every_wrap(
        self, loop: LoopRegion, segments: list[tuple[str | None, str | None, bool]], collect: set | None = None
    ) -> bool:
        """Whether no loop of any segment keeps a wrapping modulo (:meth:`_has_wrapping_modulo`) once the segment's
        cleanup folded what its range makes affine -- the check the modulo peel and split stand or fall by.

        Each ``(init, condition, peeled)`` segment is probed on ``loop`` itself (:meth:`_as_segment`); for a peeled
        iteration only the loops in its body count. ``collect`` receives the ``offset < modulus`` relations the folds
        leaned on. A probe that raises refuses the candidate."""
        for init, condition, peeled in segments:
            try:
                with self._as_segment(loop, init, condition) as clean:
                    clean(collect)
                    if any(
                        self._has_wrapping_modulo(region)
                        for region in _loops_in(loop)
                        if not (peeled and region is loop)
                    ):
                        return False
            except Exception:
                return False
        return True

    def _best_modulo_split_for(self, loop: LoopRegion, sdfg: SDFG):
        """``(x, condition_relations)`` for the band-crossing split that turns a
        genuinely-wrapping body modulo into affine, floor-correct indices on BOTH
        halves of ``loop``; ``None`` if the loop has no such wrap or no candidate
        split folds it. This is the symbolic-boundary counterpart of
        :meth:`_best_modulo_peel_for`: a bounded peel can only reach a boundary a
        constant number of iterations from an end, so a wrap whose boundary is
        symbolic (``a[(i + K) % N]``, boundary ``i = N - K``) needs a split at the
        symbolic crossing ``x = N - K`` instead. Each half's wrap then folds to a
        single-band affine index -- the near half ``i + K`` unconditionally, the far
        half ``i + K - N`` under ``K < N``. Those ``offset < modulus`` relations are
        returned as the ``if cond: par else: seq`` branch condition: the split
        (parallel) form is emitted under them and the original modular loop is the
        sequential fallback for the rest. A split is accepted as soon as it removes
        every wrapping modulo.

        Decided by range analysis alone (:meth:`_folds_every_wrap`): both halves are probed
        on ``loop`` itself under their own headers, and nothing is split until the winner
        is known."""
        if loop.pinned_sequential or not self._has_wrapping_modulo(loop):
            return None
        for x in self._modulo_split_points(loop):
            plan = self._split_plan(loop.sdfg, loop, x, middle_singleton=False)
            if not plan:
                continue
            relations: set = set()  # the branch condition
            if self._folds_every_wrap(loop, [(init, condition, False) for init, condition, _ in plan], relations):
                return x, frozenset(relations)
        return None

    def _rewrite_modulo_over_range(
        self, region: ControlFlowRegion, collect: set | None = None, saved: list[tuple[Any, list, list]] | None = None
    ):
        """Rewrite every ``Mod(arg, m)`` memlet subset in ``region``'s states to an equivalent affine form
        when ``arg`` provably stays in one band over its enclosing loops' ranges (see
        :meth:`_modulo_to_affine`). A peel that removes the wrapping boundary
        iterations leaves a remainder whose wrap-around modulo is the identity, and
        the peeled iterations themselves carry the wrapped constant index -- both are
        folded here so the body is affine and C's truncated ``%`` is never emitted.

        When ``collect`` is given, every ``offset < modulus`` relation a fold leaned
        on is added to it. The symbolic-split search reads that set back as the
        ``if cond: par else: seq`` branch condition (the fold is applied inside the
        parallel branch, where the condition already holds, so the relation guards
        the branch rather than aborting).

        When ``saved`` is given, it receives ``(subset, ranges, tile_sizes)`` -- copies of what a subset held -- before
        each subset is rewritten, so a caller probing the fold can put the subsets back."""
        import sympy

        from dace import subsets

        for st in region.states():
            ranges = self._enclosing_loop_ranges(st)
            repl: dict[Any, Any] = {}
            ranges_seen = []
            for e in st.edges():
                if e.data is None:
                    continue
                for r in (e.data.subset, e.data.other_subset):
                    if not isinstance(r, subsets.Range):
                        continue
                    ranges_seen.append(r)
                    for rng in r.ranges:
                        for expr in rng:
                            if not isinstance(expr, sympy.Basic):
                                continue
                            for mod in self._modulo_nodes(expr):
                                if mod in repl:
                                    continue
                                result = self._modulo_to_affine(mod, ranges)
                                if result is not None:
                                    affine, relations = result
                                    repl[mod] = affine
                                    if collect is not None:
                                        collect.update(relations)
            if repl:
                for r in ranges_seen:
                    if saved is not None:
                        saved.append((r, list(r.ranges), list(r.tile_sizes)))
                    r.replace(repl)

    def apply_pass(self, sdfg: SDFG, _pipeline_results: dict[str, Any]) -> int | None:
        """Index-set split each stuck loop at a point taken from its body. Returns the number of loops rewritten or
        None.

        The point ``x`` is solved for, not guessed: from an interior equality guard (``if i == x``), or from a
        broadcast/self-conflict read (``a[i] = a[c]``, solving ``f(x) == c``). The carve is [start, x-1] + {x} +
        [x+1, end], and ``_split_loop_at`` drops whichever side is empty -- so a point ON a boundary yields a peel of
        one, which is why there is no separate peel stage. The carve regroups the loop's own iterations only while
        ``start <= x <= end``, and a loop-invariant ``x`` need not satisfy it (a free ``K`` in ``if i == K``), so an
        unproven side is clamped to the loop's own bound, or the split guarded when only bare bounds map, rather than
        assumed. A loop no derived point reaches is left alone, sequential and correct. A wrapping body modulo is
        :class:`ModuloBandSplit`'s, which runs before the first lift."""
        if self.peel_limit <= 0 or not _loops(sdfg):
            return None
        before = {id(loop) for loop in _loops(sdfg)}
        rewritten: list[LoopRegion] = []
        loops = _Surviving(sdfg)
        for loop in loops:
            found = self._best_split_for(loop, sdfg)
            if found is None:
                continue
            x, middle_singleton, guarded = found
            relations = self._split_range_relations(loop, x)
            if relations is None:
                continue
            self._specialize_index_set_split(
                sdfg, loop, x, relations, middle_singleton=middle_singleton, guarded=guarded
            )
            loops.changed()
            rewritten.append(loop)
        # There is deliberately no separate boundary-peel stage. A boundary peel IS an index-set split
        # at a boundary point: ``_split_loop_at`` drops the side that would be empty, so ``x == end``
        # emits [start, end-1] + {end} -- a back-peel of one -- and the guard already reaches it. The old
        # stage searched a blind 3-directions x peel_limit grid per loop (24 speculative peels, each a
        # deepcopy + peel + validate + a full mappability recount) and, measured across 151 TSVC kernels,
        # all of tsvc_2_5 and 6 polybench kernels, produced ZERO peels while costing 86.5% of the whole
        # canonicalization pipeline on CloudSC (5398s of 6242s). Every peel that does fire comes from
        # ModuloBandSplit; every boundary case that resolves comes from the split. Nor is an
        # iteration-variable INEQUALITY guard promoted to a split point to compensate: it bounds the run
        # rather than marking a boundary between a special case and the rest, so there is nothing for a
        # split to carve out. No corpus kernel asks for one, and an attempt to add them regressed nussinov
        # (a point derived in the ENCLOSING loop's variable; three InvalidSDFGEdgeError failures, root
        # cause never pinned down) -- so the evidence for the feature was zero and the evidence against it
        # was three tests.
        return self._finish(sdfg, before, rewritten)

    def _finish(self, sdfg: SDFG, before: set[int], rewritten: list[LoopRegion]) -> int | None:
        """Report the loops a rewrite left behind to ``segments``, validate once, and return the count or None."""
        if rewritten and self._segments is not None:
            # New loops, and a rewritten loop that survives as one of its own segments.
            kept = {id(loop) for loop in rewritten}
            self._segments.extend(loop for loop in _loops(sdfg) if id(loop) not in before or id(loop) in kept)
        if rewritten and self.validate:
            sdfg.validate()
        return len(rewritten) or None

    def _specialize_modulo_rewrite(self, sdfg: SDFG, loop: LoopRegion, rewrite, relations):
        """Replace ``loop`` with ``if (offset < modulus) { band split into affine
        maps } else { original modular loop }``.

        The far split half's fold to ``i + K - N`` is value-correct only below the
        modulus, so the split (parallel) form is emitted as the true branch guarded
        by ``relations`` (``K < N``) and the untouched modular loop -- correct for
        any nonnegative offset via C's floor-mod -- is the sequential fallback. With
        no relation (an unconditional fold) the split is applied in place, no branch.
        """
        from dace.codegen.common import sym2cpp
        from dace.transformation.passes.loop_specialization import specialize_loop_under_condition

        if not relations:
            if rewrite(loop):
                self._clean_peeled_remainder(sdfg)
            return
        condition = " && ".join(sym2cpp(r) for r in sorted(relations, key=str))

        def _parallelize(par_loop, par_region, _owner):
            if rewrite(par_loop):
                self._clean_peeled_remainder(par_region)

        return specialize_loop_under_condition(loop, condition, _parallelize, sdfg)


class ModuloBandSplit(BestEffortLoopPeeling):
    """Fold every wrapping body modulo into affine bands, before the first lift parallelizes anything.

    ``a[(i + K) % N]`` splits at ``i = N - K`` into ``[0, N - K)`` reading ``a[i + K]`` and ``[N - K, N)`` reading
    ``a[i + K - N]``: two affine bands, the form a polyhedral dependence test (and ``LoopToMap``) reads directly.
    A wrap a constant number of iterations from an end is peeled instead (the smallest ``(count, direction)`` within
    ``peel_limit``). Run before the lift, so a loop the dependence proof would map as a modular scatter maps as its
    bands instead; it is a correctness fix as much as a parallelism one -- a wrap left in place emits C's truncated
    ``%`` and computes the wrong boundary value -- so it rewrites a loop ``LoopToMap`` already accepts too.
    """

    def apply_pass(self, sdfg: SDFG, _pipeline_results: dict[str, Any]) -> int | None:
        """Peel or band-split each loop with a wrapping body modulo. Returns the number of loops rewritten or None.

        A wrap whose boundary is symbolic -- unreachable by any constant-count peel -- is *specialized* into
        ``if (K < N) { band split into affine loops } else { original modular loop }``: the far band's fold is
        value-correct only below the modulus, so the untouched modular loop is kept as the sequential fallback."""
        if self.peel_limit <= 0 or not _loops(sdfg):
            return None
        before = {id(loop) for loop in _loops(sdfg)}
        rewritten: list[LoopRegion] = []
        loops = _Surviving(sdfg)
        for loop in loops:
            best = self._best_modulo_peel_for(loop, sdfg)
            if best is not None:
                count, direction, relations, needs_fallback = best
                conditional = self._specialize_modulo_rewrite(
                    sdfg, loop, lambda target: self._peel_one_loop(sdfg, target, count, direction), relations
                )
                if conditional is not None and not needs_fallback:
                    conditional.remove_branch(conditional.branches[-1][1])
                loops.changed()
                rewritten.append(loop)
        # Only fires when a wrap survived the peel (constant offsets are handled there).
        loops = _Surviving(sdfg)
        for loop in loops:
            res = self._best_modulo_split_for(loop, sdfg)
            if res is not None:
                x, relations = res
                self._specialize_modulo_rewrite(
                    sdfg, loop, lambda target: self._split_loop_at(sdfg, target, x, middle_singleton=False), relations
                )
                loops.changed()
                rewritten.append(loop)
        return self._finish(sdfg, before, rewritten)
