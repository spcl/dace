# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Version loops that are parallel only under a premise, one contract table.

A loop that is parallel (or simpler) only if a property of the input holds becomes
``if check: fast_version else: original``, where ``check`` is a run-time test hoisted
out of every loop and evaluated once. Every such property is a fact kind of
``doc/design/premises.md``; every rewrite reads facts, never re-derives them.

One pass walks candidate loops once, tries the contracts in a fixed order, hoists each
check out of every enclosing loop that leaves its containers unchanged (O(1) checks
first) and shares one check per container among all loops that need it, then versions
through :func:`~dace.transformation.passes.loop_specialization.specialize_loop_under_condition`.
Each former member pass is one :class:`Contract` row; their candidate walking and check
hoisting code is gone.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import sympy

from dace import SDFG, Memlet, dtypes, properties, subsets, symbolic
from dace.sdfg import nodes
from dace.sdfg.state import ControlFlowBlock, ControlFlowRegion, LoopRegion, SymbolResolver
from dace.transformation import pass_pipeline as ppl
from dace.transformation.interstate import loop_to_map
from dace.transformation.interstate.loop_to_map import LoopLift, Refusal
from dace.transformation.passes.analysis import array_facts, loop_analysis
from dace.transformation.passes.loop_specialization import specialize_loop_under_condition
from dace.transformation.passes.parallelization.contracts.under_constraint import attached
from dace.transformation.transformation import explicit_cf_compatible

#: A fact about a container the dependence check may assume, with its container.
Fact = array_facts.Fact
#: The premise kinds of ``doc/design/premises.md``.
FactKind = array_facts.FactKind


@dataclass(frozen=True)
class Contract:
    """One premise under which a loop versions.

    ``hypothesis`` returns the ``(container, fact)`` pairs the dependence check may
    assume for the loop: ``None`` when the contract has no case on it, ``[]`` when its
    case needs no solver assumptions (an O(1) check justifies the rewrite alone).
    ``check`` builds the run-time test for the assumed facts and returns its condition,
    or ``None`` when the test cannot be built; a ``None`` check means the contract
    applies declared only, which needs no versioning. ``rewrite`` lifts the true-branch
    clone into its fast arm.
    """

    #: What the row versions (the member pass it replaces).
    name: str
    #: The premises.md kind the row versions under.
    fact: FactKind
    #: Extra facts the dependence check may assume.
    hypothesis: Callable[[LoopRegion, SDFG], list[Fact] | None]
    #: The run-time test for the assumed facts, or ``None`` when declared only.
    check: Callable[[LoopRegion, SDFG], str | None] | None
    #: The fast arm: lift the true-branch clone with its owner.
    rewrite: Callable[[LoopRegion, SDFG], bool]


#: The refusals a segment fact can settle: stores of two iterations that may meet.
WRITE_REFUSALS = (Refusal.NON_UNIQUE_WRITE, Refusal.DYNAMIC_WRITE, Refusal.OVERLAPPING_WRITES)


def assumption_host(loop: LoopRegion, tables: set[str], names: set[str]) -> ControlFlowBlock:
    """The outermost block around ``loop`` (``loop`` itself at the least) before which facts about ``tables`` can be
    checked once: no enclosing loop on the way writes a table or binds a name the facts read."""
    host: ControlFlowBlock = loop
    region = loop.parent_graph
    while isinstance(region, LoopRegion):
        if any(array_facts.writes(region, table) for table in tables) or names & (
            {region.loop_variable} | array_facts.assigned_in(region).keys()
        ):
            break
        host, region = region, region.parent_graph
    return host


def fact_names(fact: symbolic.Premise) -> set[str]:
    """The symbol names a fact about a container reads."""
    return {str(x) for bound in (fact.lo, fact.hi, fact.width) if bound is not None for x in bound.free_symbols}


def spelling(value: Any) -> str:
    """The spelling of a symbolic fact bound for sharing keys and checked-fact comparison (``""`` when open)."""
    return "" if value is None else symbolic.symstr(value)


def overlap_step(width: Any) -> str:
    """The code of the check's tasklet: 1 where segment ``c`` runs into segment ``c + 1``."""
    return f"__out = 1 if __hi < __lo + ({width}) else 0"


def add_segment_check(sdfg: SDFG, host: ControlFlowBlock, table: str, fact: symbolic.Premise) -> str:
    """Count, in one parallel pass right before ``host``, the adjacent pairs of ``table`` whose segments overlap (as
    ``nondecreasing_check`` counts descents). Returns the condition under which ``fact`` holds."""
    count = sdfg.find_new_symbol(f"{table}_overlaps")
    sdfg.add_symbol(count, dtypes.int64)
    total = sdfg.add_array(f"{count}_total", [1], dtypes.int64, transient=True, find_new_name=True)[0]
    region = host.parent_graph
    scan = region.add_state_before(
        host, f"{count}_check", is_start_block=region.start_block is host, assignments={count: f"{total}[0]"}
    )
    zero = region.add_state_before(scan, f"{count}_zero", is_start_block=region.start_block is scan)
    init = zero.add_tasklet(f"{count}_zero", {}, {"__out": None}, "__out = 0")
    zero.add_edge(init, "__out", zero.add_write(total), None, Memlet(f"{total}[0]"))
    index = f"{count}_c"
    entry, exit_ = scan.add_map(f"{count}_scan", {index: f"{fact.lo}:{fact.hi}"})
    entry.specialization_hint = (
        f"runtime check: one pass over {table} (O(n)) counts the adjacent segments of width {fact.width} that "
        f"overlap into {count}; the loop after it branches on {count}"
    )
    step = scan.add_tasklet(f"{count}_step", {"__lo": None, "__hi": None}, {"__out": None}, overlap_step(fact.width))
    source = scan.add_read(table)
    scan.add_memlet_path(source, entry, step, dst_conn="__lo", memlet=Memlet(f"{table}[{index}]"))
    scan.add_memlet_path(source, entry, step, dst_conn="__hi", memlet=Memlet(f"{table}[{index} + 1]"))
    scan.add_memlet_path(
        step, exit_, scan.add_write(total), src_conn="__out", memlet=Memlet(f"{total}[0]", wcr="lambda a, b: a + b")
    )
    return f"({count} == 0) and (({fact.width}) >= 0)"


def assume_in_arm(region: ControlFlowRegion, table: str, fact: symbolic.Premise) -> None:
    """Declare ``fact`` about ``table`` on every nested SDFG of ``region`` (the guarded arm) that takes the whole table
    under the same symbol names: those SDFGs run only where the check passed, so the dependence tests and the WCR
    revert in them read the fact as declared."""
    declared = symbolic.Premise(fact.kind, fact.lo, fact.hi, width=fact.width)
    for state in array_facts.states_of(region):
        for node in state.nodes():
            if not isinstance(node, nodes.NestedSDFG):
                continue
            inner = node.sdfg
            edges = [e for e in state.in_edges(node) if e.dst_conn and e.data.data == table]
            if len(edges) != 1 or edges[0].dst_conn not in inner.arrays or inner.arrays[edges[0].dst_conn].transient:
                continue
            outer = state.sdfg.arrays[table]
            if edges[0].data.subset.num_elements() != outer.total_size:
                continue
            if any(str(node.symbol_mapping.get(n, "")) != n for n in declared.names()):
                continue
            inner.add_data_assumption(edges[0].dst_conn, declared)


def segment_case(loop: LoopRegion, sdfg: SDFG) -> tuple[str, str, symbolic.Premise] | None:
    """``(refused container, index table, proven fact)`` when the loop stores one segment per iteration and the solver
    proves the segments disjoint under a ``DISJOINT_SEGMENTS`` hypothesis on the index table; ``None`` otherwise."""
    # avoid an import cycle
    from dace.transformation.passes.parallelization.parallelize_loops import loop_parallelizes

    probe = LoopLift()
    if loop_parallelizes(loop, probe):
        return None
    refusal = probe.last_refusal
    if refusal is None or refusal.container is None or refusal.kind not in WRITE_REFUSALS:
        return None
    name = refusal.container
    contract = frozenset({name})
    lift = LoopLift()
    lift.contract_arrays = lift.contract_reads = contract
    if not loop_parallelizes(loop, lift):
        return None
    hypotheses = array_facts.segment_hypotheses(sdfg, loop, name)
    tabled = next(
        (
            (table, fact)
            for table, fact in hypotheses
            if array_facts.conflict_free_under_facts(sdfg, loop, name, assumed=[(table, fact)])
        ),
        None,
    )
    if tabled is None:
        return None
    return name, tabled[0], tabled[1]


def footprint_case(loop: LoopRegion, sdfg: SDFG) -> tuple[str, str] | None:
    """``(refused container, O(1) separation condition)`` when a nest reads one part of a container and writes another
    (mg's prolongation of a packed multigrid hierarchy) and the swept read and write hulls are apart; ``None``
    otherwise."""
    # avoid an import cycle
    from dace.transformation.passes.parallelization.parallelize_loops import loop_parallelizes

    probe = LoopLift()
    if loop_parallelizes(loop, probe):
        return None
    refusal = probe.last_refusal
    if refusal is None or refusal.container is None or refusal.kind is not Refusal.CARRIED_DEPENDENCE:
        return None
    name = refusal.container
    lift = LoopLift()
    lift.contract_reads = frozenset({name})
    if not loop_parallelizes(loop, lift):
        return None
    condition = separation(loop, name)
    if condition is None:
        return None
    return name, condition


def checked_segment(loop: LoopRegion, table: str, fact: symbolic.Premise) -> bool:
    """Whether a segment check dominating ``loop`` established ``fact`` about ``table`` at run time: the true arm runs
    only where the check passed, so the rewrite pins its lift to the checked fact instead of re-deriving it."""

    checked = array_facts.checked_fact(loop, table)
    if checked is None or checked.kind is not fact.kind:
        return False
    return all(
        spelling(got) == spelling(want)
        for got, want in ((checked.lo, fact.lo), (checked.hi, fact.hi), (checked.width, fact.width))
    )


@explicit_cf_compatible
def disjoint_hypothesis(loop: LoopRegion, sdfg: SDFG) -> list[Fact] | None:
    """The ``DISJOINT_SEGMENTS`` facts the dependence check may assume for ``loop``: the proven segment hypothesis,
    ``[]`` when the O(1) footprints check justifies the rewrite alone, ``None`` when neither mode applies."""
    if footprint_case(loop, sdfg) is not None:
        return []
    proven = segment_case(loop, sdfg)
    if proven is None:
        return None
    name, table, fact = proven
    del name
    return [(table, fact)]


@explicit_cf_compatible
def disjoint_check(loop: LoopRegion, sdfg: SDFG) -> str | None:
    """The run-time condition under which ``loop`` is conflict-free: the O(1) separation of its read and written parts
    first, else one shared parallel pass counting the overlapping segments of its index table; ``None`` when neither
    can be built."""
    cased = footprint_case(loop, sdfg)
    if cased is not None:
        unused, condition = cased
        return condition
    proven = segment_case(loop, sdfg)
    if proven is None:
        return None
    name, table, fact = proven
    del name
    host = assumption_host(loop, {table}, fact_names(fact))
    return add_segment_check(sdfg, host, table, fact)


@explicit_cf_compatible
def disjoint_rewrite(par_loop: LoopRegion, owner: SDFG) -> bool:
    """Lift the true-branch clone with its segment-owned container's conflicts waived (owner-computes, no WCR), or the
    whole footprints nest with its reads waived; :returns: whether the clone lifted."""
    # avoid an import cycle
    from dace.transformation.passes.parallelization.parallelize_loops import loop_parallelizes, parallelize_loop

    del owner
    sdfg = par_loop.sdfg
    # The emitted segment check dominates the clone: pin the lift to the fact it established, which the fallback
    # lacks, instead of the refusal the checked fact now settles (the plain probe accepts inside the true arm).
    for name in sorted(par_loop.read_and_write_sets()[1]):
        for table, fact in array_facts.segment_hypotheses(sdfg, par_loop, name):
            if not checked_segment(par_loop, table, fact):
                continue
            if array_facts.conflict_free_under_facts(sdfg, par_loop, name, assumed=[(table, fact)]) is None:
                continue
            contract = frozenset({name})
            if not parallelize_loop(sdfg, par_loop, contract_arrays=contract, contract_reads=contract, propagate=False):
                return False
            assume_in_arm(par_loop.parent_graph, table, fact)
            return True
    probe = LoopLift()
    if loop_parallelizes(par_loop, probe):
        return False
    refusal = probe.last_refusal
    if refusal is None or refusal.container is None or refusal.kind is not Refusal.CARRIED_DEPENDENCE:
        return False
    name = refusal.container
    lift = LoopLift()
    lift.contract_reads = frozenset({name})
    if not loop_parallelizes(par_loop, lift):
        return False
    if separation(par_loop, name) is None:
        return False
    labels = [region.label for region in par_loop.all_control_flow_regions() if isinstance(region, LoopRegion)]
    # Outermost first: an inner loop lifts inside the map the outer one became
    if not parallelize_loop(sdfg, par_loop, contract_reads=frozenset({name}), propagate=False):
        return False
    for label in labels[1:]:
        region = next(
            (
                region
                for region in par_loop.all_control_flow_regions(recursive=True)
                if isinstance(region, LoopRegion) and region.label == label
            ),
            None,
        )
        if region is not None and region.loop_variable:
            parallelize_loop(region.sdfg, region, contract_reads=frozenset({name}), propagate=False)
    return True


#: The ``GuardDisjointSegments`` row: a loop whose iterations each update their own segment of a container versions on
#: a run-time check that the segments are disjoint (lavaMD's box loop, a block scatter); a nest that reads one part of
#: a container and writes another versions on an O(1) check that the parts are apart (mg's prolongation).
DISJOINT_SEGMENTS_ROW = Contract(
    name="disjoint_segments",
    fact=FactKind.DISJOINT_SEGMENTS,
    hypothesis=disjoint_hypothesis,
    check=disjoint_check,
    rewrite=disjoint_rewrite,
)


def nest_bounds(loop: LoopRegion) -> list[tuple[str, Any, Any]] | None:
    """``(name, lo, hi)`` of ``loop``'s iterator and of every loop and map inside it (not through nested SDFGs),
    innermost first; ``None`` when a range is unknown or steps down."""
    bounds = []
    for region in [loop, *(r for r in loop.all_control_flow_regions() if isinstance(r, LoopRegion))]:
        if not region.loop_variable:
            return None
        start, end = loop_analysis.get_init_assignment(region), loop_analysis.get_loop_end(region)
        step = loop_analysis.get_loop_stride(region)
        if start is None or end is None or step is None or not sympy.sympify(step).is_positive:
            return None
        bounds.append((region.loop_variable, start, end))
    for state in array_facts.states_of(loop):
        for node in state.nodes():
            if isinstance(node, nodes.MapEntry):
                for param, (lo, hi, step) in zip(node.map.params, node.map.range):
                    if not sympy.sympify(step).is_positive:
                        return None
                    bounds.append((param, lo, hi))
    return list(reversed(bounds))


def footprints(loop: LoopRegion, name: str) -> tuple[list[subsets.Subset], list[subsets.Subset]] | None:
    """The subsets ``loop`` writes and reads of ``name``, the accesses inside a nested SDFG one by one
    (:func:`loop_to_map.exact_accesses`); ``None`` when one is not known."""
    stores, loads = [], []
    resolver = SymbolResolver()
    for state in array_facts.states_of(loop):
        for node in state.data_nodes():
            if node.data != name:
                continue
            for edge in state.in_edges(node):
                if not edge.data.is_empty():
                    exact = loop_to_map.exact_accesses(state, edge, resolver)
                    stores += [edge.data.get_dst_subset(edge, state)] if exact is None else [a.subset for a in exact]
            for edge in state.out_edges(node):
                if not edge.data.is_empty():
                    loads += loop_to_map.read_subsets(state, edge, None, resolver)
    if any(s is None for s in stores + loads):
        return None
    return stores, loads


def overlap_forced(read: tuple[Any, Any], written: tuple[Any, Any], facts: symbolic.Facts) -> bool:
    """Whether the read hull meets the written one whenever the nest writes two elements: a separation only an empty
    or one-element write satisfies versions nothing (``a[i] = a[0] + b[i]``, TSVC s118, a triangular sweep)."""
    span = written[1] - written[0]
    return all(
        symbolic.provably_nonnegative(gap, facts) or symbolic.provably_nonnegative(gap - span + 1, facts)
        for gap in (written[1] - read[0], read[1] - written[0])
    )


def separation(loop: LoopRegion, name: str) -> str | None:
    """The condition under which no element ``loop`` reads of the one-dimensional ``name`` is one it writes, other
    than the very element an iteration updates: the hull of every read lies before or after the hull of every write,
    each swept over the whole nest (``offs[up] + (2 * nc)**3 <= offs[up + 1]`` in mg's prolongation). The hulls read
    only names fixed before ``loop``; ``None`` when one cannot be bounded so, or when the hulls meet whenever
    the nest writes two elements (:func:`overlap_forced`)."""
    if len(loop.sdfg.arrays[name].shape) != 1:
        return None
    bounds, found = nest_bounds(loop), footprints(loop, name)
    if bounds is None or found is None or not found[0]:
        return None
    heads = {n: symbolic.pystr_to_symbolic(v) for n, v in loop_to_map.invariant_heads(loop).items()}
    inner = {n for n, unused, unused2 in bounds}
    assigned = {n for e in loop.all_interstate_edges() for n in e.data.assignments}
    facts = SymbolResolver().facts_at(loop)

    def hull(subset: subsets.Subset) -> tuple[Any, Any] | None:
        box = loop_to_map.swept_hull(subset, bounds, facts) if subset.dims() == 1 else None
        if box is None:
            return None
        ((lo, hi, unused),) = box.ndrange()
        lo, hi = (
            sympy.sympify(b).xreplace({x: heads[str(x)] for x in sympy.sympify(b).free_symbols if str(x) in heads})
            for b in (lo, hi)
        )
        names = {str(x) for x in lo.free_symbols | hi.free_symbols}
        return None if names & (inner | assigned) else (lo, hi)

    stores, loads = found
    clauses = []
    for load in loads:
        if any(load == store for store in stores):
            continue
        read = hull(load)
        for store in stores:
            written = hull(store)
            if read is None or written is None or overlap_forced(read, written, facts):
                return None
            clauses.append(
                f"(({symbolic.symstr(written[1])}) < ({symbolic.symstr(read[0])}) or "
                f"({symbolic.symstr(read[1])}) < ({symbolic.symstr(written[0])}))"
            )
    return " and ".join(clauses) or None


def rewrite_callback(
    rewrite: Callable[[LoopRegion, SDFG], bool],
) -> Callable[[LoopRegion, ControlFlowRegion, SDFG], None]:
    """The :func:`specialize_loop_under_condition` callback running a row's ``rewrite`` on the true-branch clone."""

    def parallelize(par_loop: LoopRegion, par_region: ControlFlowRegion, owner: SDFG) -> None:
        del par_region
        rewrite(par_loop, owner)

    return parallelize


@properties.make_properties
@explicit_cf_compatible
class VersionUnderPremises(ppl.Pass):
    """Version every loop the solver proves parallel under a contract's hypothesis, behind its run-time check.

    One walk over candidate loops; per loop the contracts in order; the first whose hypothesis the loop needs and
    whose check builds versions through :func:`specialize_loop_under_condition`. Segment checks are hoisted per
    container (``assumption_host``) and shared by every loop they dominate; O(1) checks need no hoisting and are
    rebuilt per loop.
    """

    CATEGORY: str = "Parallelization"

    #: The contract rows, cheapest check first; each member pass became one row.
    contracts: tuple[Contract, ...] = (DISJOINT_SEGMENTS_ROW,)

    def __init__(self) -> None:
        super().__init__()

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> set[type[ppl.Pass] | ppl.Pass]:
        return set()

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: how many loops were versioned, or ``None`` if none were."""
        del pipeline_results
        versioned = 0
        # (contract, table, fact) -> the emitted checks, with the host each dominates: one check per container,
        # shared by every loop it covers. O(1) checks emit nothing and skip this sharing.
        checks: dict[tuple[str, str], list[tuple[ControlFlowBlock, str]]] = {}
        for sd in sdfg.all_sdfgs_recursive():
            for region in list(sd.all_control_flow_regions()):
                if not (isinstance(region, LoopRegion) and region.loop_variable and not region.pinned_sequential):
                    continue
                loop = region
                # A loop inside a loop versioned above sits in the copy left behind, no longer in the SDFG
                if not attached(loop, sd):
                    continue
                for contract in self.contracts:
                    assumed = contract.hypothesis(loop, loop.sdfg)
                    if assumed is None:
                        continue
                    if assumed:
                        tables = {table for table, unused in assumed}
                        names = {
                            str(x)
                            for unused, fact in assumed
                            for bound in (fact.lo, fact.hi, fact.width)
                            if bound is not None
                            for x in bound.free_symbols
                        }
                        host = assumption_host(loop, tables, names)
                        key = (
                            contract.name,
                            ";".join(
                                f"{table}:{fact.kind}:{spelling(fact.lo)}:{spelling(fact.hi)}:{spelling(fact.width)}"
                                for table, fact in assumed
                            ),
                        )
                        condition = next(
                            (known for known_host, known in checks.get(key, []) if known_host is host), None
                        )
                        if condition is None:
                            if contract.check is None:
                                continue
                            condition = contract.check(loop, loop.sdfg)
                            if condition is None:
                                continue
                            checks.setdefault(key, []).append((host, condition))
                    else:
                        if contract.check is None:
                            continue
                        condition = contract.check(loop, loop.sdfg)
                        if condition is None:
                            continue
                    specialize_loop_under_condition(
                        loop, condition, rewrite_callback(contract.rewrite), loop.sdfg, pin=False
                    )
                    versioned += 1
                    break
        return versioned or None
