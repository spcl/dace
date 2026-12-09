# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Version a loop whose iterations each update their own segment of a container on a run-time check that the segments
are disjoint.

A loop ``for l: fv[T[l] : T[l] + W] += ...`` (lavaMD's box loop, a block scatter) is conflict-free exactly when the
segments ``[T[l], T[l] + W)`` do not overlap. When nothing declares that (a ``DISJOINT_SEGMENTS`` fact, which the
dependence test reads directly), the solver proves the loop conflict-free under the fact as a hypothesis
(:func:`~dace.transformation.passes.analysis.array_facts.segment_hypotheses`), and this pass checks it at run time:
one parallel ``O(len(T))`` count of the pairs with ``T[x + 1] < T[x] + W``, hoisted out of every enclosing loop that leaves ``T`` and ``W``
unchanged, then ``if ok: owner-computes map else: original loop`` (which later passes still map with atomic updates).

:class:`GuardDisjointSegments` with ``footprints`` versions a nest that reads one part of a container and writes another (mg's
prolongation of a packed multigrid hierarchy) on an ``O(1)`` check that the swept read and write hulls are apart.
"""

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
from dace.transformation.transformation import explicit_cf_compatible

#: The refusals a segment fact can settle: stores of two iterations that may meet.
WRITE_REFUSALS = (Refusal.NON_UNIQUE_WRITE, Refusal.DYNAMIC_WRITE, Refusal.OVERLAPPING_WRITES)


def check_host(loop: LoopRegion, table: str, fact: symbolic.DataFact) -> ControlFlowBlock:
    """The outermost block around ``loop`` (``loop`` itself at the least) before which ``fact`` about ``table`` can be
    checked once: no enclosing loop on the way writes the table or binds a name the fact reads."""
    names = {str(x) for b in (fact.lo, fact.hi, fact.width) for x in b.free_symbols}
    host: ControlFlowBlock = loop
    region = loop.parent_graph
    while isinstance(region, LoopRegion):
        if array_facts.writes(region, table) or names & (
            {region.loop_variable} | array_facts.assigned_in(region).keys()
        ):
            break
        host, region = region, region.parent_graph
    return host


def overlap_step(width: Any) -> str:
    """The code of the check's tasklet: 1 where segment ``c`` runs into segment ``c + 1``."""
    return f"__out = 1 if __hi < __lo + ({width}) else 0"


def add_segment_check(sdfg: SDFG, host: ControlFlowBlock, table: str, fact: symbolic.DataFact) -> str:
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


def assume_in_arm(region: ControlFlowRegion, table: str, fact: symbolic.DataFact) -> None:
    """Declare ``fact`` about ``table`` on every nested SDFG of ``region`` (the guarded arm) that takes the whole table
    under the same symbol names: those SDFGs run only where the check passed, so the dependence tests and the WCR
    revert in them read the fact as declared."""
    declared = symbolic.DataFact(fact.kind, fact.lo, fact.hi, width=fact.width)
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


@properties.make_properties
@explicit_cf_compatible
class GuardDisjointSegments(ppl.Pass):
    """Version every loop the solver proves conflict-free under a ``DISJOINT_SEGMENTS`` hypothesis on its run-time
    check; the parallel arm lifts with the segment-owned container's conflicts waived (owner-computes, no WCR). With
    ``footprints``, the disjoint parts are a read and a written part of one container
    (:func:`version_disjoint_footprints`)."""

    CATEGORY: str = "Parallelization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> set[type[ppl.Pass] | ppl.Pass]:
        return set()

    footprints = properties.Property(
        dtype=bool, default=False, desc="Version on disjoint read and write footprints instead of segments."
    )

    def __init__(self, footprints: bool = False) -> None:
        super().__init__()
        self.footprints = footprints

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: how many loops were versioned, or ``None`` if none were."""
        if self.footprints:
            return version_disjoint_footprints(sdfg) or None
        # avoid an import cycle
        from dace.transformation.passes.parallelization.parallelize_loops import loop_parallelizes, parallelize_loop

        versioned = 0
        loops = [
            region
            for sd in sdfg.all_sdfgs_recursive()
            for region in sd.all_control_flow_regions()
            if isinstance(region, LoopRegion) and region.loop_variable and not region.pinned_sequential
        ]
        for loop in loops:
            probe = LoopLift()
            if loop_parallelizes(loop, probe):
                continue
            refusal = probe.last_refusal
            if refusal is None or refusal.container is None or refusal.kind not in WRITE_REFUSALS:
                continue
            name = refusal.container
            contract = frozenset({name})
            lift = LoopLift()
            lift.contract_arrays = lift.contract_reads = contract
            if not loop_parallelizes(loop, lift):
                continue
            hypotheses = array_facts.segment_hypotheses(loop.sdfg, loop, name)
            tabled = next(
                (
                    (table, fact)
                    for table, fact in hypotheses
                    if array_facts.conflict_free_under_facts(loop.sdfg, loop, name, assumed=[(table, fact)])
                ),
                None,
            )
            if tabled is None:
                continue
            table, fact = tabled

            def parallelize(par_loop: LoopRegion, par_region: ControlFlowRegion, owner: SDFG) -> None:
                del owner
                if parallelize_loop(
                    par_loop.sdfg, par_loop, contract_arrays=contract, contract_reads=contract, propagate=False
                ):
                    assume_in_arm(par_region, table, fact)

            condition = add_segment_check(loop.sdfg, check_host(loop, table, fact), table, fact)
            # Unpinned: overlapping segments still map, with atomic updates
            specialize_loop_under_condition(loop, condition, parallelize, loop.sdfg, pin=False)
            versioned += 1
        return versioned or None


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


@explicit_cf_compatible
def version_disjoint_footprints(sdfg: SDFG) -> int:
    """Version every loop a read-after-write conflict on one container keeps sequential, on an ``O(1)`` check that
    the container's read and written parts are disjoint over the whole nest (:func:`separation`); the parallel arm
    lifts the nest with those reads waived (the write conflicts are still tested). mg's prolongation reads the
    coarse level and writes the fine one of one packed array. :returns: how many loops were versioned."""
    # avoid an import cycle
    from dace.transformation.passes.parallelization.parallelize_loops import loop_parallelizes, parallelize_loop

    versioned = 0
    loops = [
        region
        for sd in sdfg.all_sdfgs_recursive()
        for region in sd.all_control_flow_regions()
        if isinstance(region, LoopRegion) and region.loop_variable and not region.pinned_sequential
    ]
    # Outermost first: a nest is versioned once, at its top
    done: list[LoopRegion] = []
    for loop in loops:
        if any(loop_to_map.in_region(loop, outer) for outer in done):
            continue
        probe = LoopLift()
        if loop_parallelizes(loop, probe):
            continue
        refusal = probe.last_refusal
        if refusal is None or refusal.container is None or refusal.kind is not Refusal.CARRIED_DEPENDENCE:
            continue
        name = refusal.container
        contract = frozenset({name})
        lift = LoopLift()
        lift.contract_reads = contract
        if not loop_parallelizes(loop, lift):
            continue
        condition = separation(loop, name)
        if condition is None:
            continue

        def parallelize(par_loop: LoopRegion, par_region: ControlFlowRegion, owner: SDFG) -> None:
            del owner
            labels = [r.label for r in par_loop.all_control_flow_regions() if isinstance(r, LoopRegion)]
            # Outermost first: an inner loop lifts inside the map the outer one became
            if not parallelize_loop(par_loop.sdfg, par_loop, contract_reads=contract, propagate=False):
                return
            for label in labels[1:]:
                region = next(
                    (
                        r
                        for r in par_region.all_control_flow_regions(recursive=True)
                        if isinstance(r, LoopRegion) and r.label == label
                    ),
                    None,
                )
                if region is not None and region.loop_variable:
                    parallelize_loop(region.sdfg, region, contract_reads=contract, propagate=False)

        specialize_loop_under_condition(loop, condition, parallelize, loop.sdfg, pin=False)
        done.append(loop)
        versioned += 1
    return versioned
