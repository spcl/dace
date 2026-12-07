# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Version a loop whose iterations each update their own segment of a container on a run-time check that the segments
are disjoint.

A loop ``for l: fv[T[l] : T[l] + W] += ...`` (lavaMD's box loop, a block scatter) is conflict-free exactly when the
segments ``[T[l], T[l] + W)`` do not overlap. When nothing declares that (a ``DISJOINT_SEGMENTS`` fact, which the
dependence test reads directly), the solver proves the loop conflict-free under the fact as a hypothesis
(:func:`~dace.transformation.passes.analysis.array_facts.segment_hypotheses`), and this pass checks it at run time:
one parallel ``O(len(T))`` count of the pairs with ``T[x + 1] < T[x] + W``, hoisted out of every enclosing loop that leaves ``T`` and ``W``
unchanged, then ``if ok: owner-computes map else: original loop`` (which later passes still map with atomic updates).
"""

from typing import Any

from dace import SDFG, Memlet, dtypes, symbolic
from dace.sdfg import nodes
from dace.sdfg.state import ControlFlowBlock, ControlFlowRegion, LoopRegion
from dace.transformation import pass_pipeline as ppl
from dace.transformation.interstate.loop_to_map import LoopLift, Refusal
from dace.transformation.passes.analysis import array_facts
from dace.transformation.passes.loop_specialization import specialize_loop_under_condition
from dace.transformation.transformation import explicit_cf_compatible

#: The refusals a segment fact can settle: stores of two iterations that may meet.
WRITE_REFUSALS = (Refusal.NON_UNIQUE_WRITE, Refusal.DYNAMIC_WRITE, Refusal.OVERLAPPING_WRITES)


def check_host(loop: LoopRegion, fact: array_facts.ArrayFact) -> ControlFlowBlock:
    """The outermost block around ``loop`` (``loop`` itself at the least) before which ``fact`` can be checked once:
    no enclosing loop on the way writes the table or binds a name the fact reads."""
    names = {str(x) for b in (fact.lo, fact.hi, fact.width) for x in b.free_symbols}
    host: ControlFlowBlock = loop
    region = loop.parent_graph
    while isinstance(region, LoopRegion):
        if array_facts.writes(region, fact.array) or names & (
            {region.loop_variable} | array_facts.assigned_in(region).keys()
        ):
            break
        host, region = region, region.parent_graph
    return host


def overlap_step(width: Any) -> str:
    """The code of the check's tasklet: 1 where segment ``c`` runs into segment ``c + 1``."""
    return f"__out = 1 if __hi < __lo + ({width}) else 0"


def add_segment_check(sdfg: SDFG, host: ControlFlowBlock, fact: array_facts.ArrayFact) -> str:
    """Count, in one parallel pass right before ``host``, the adjacent pairs of the table whose segments overlap (as
    ``nondecreasing_check`` counts descents). Returns the condition under which ``fact`` holds."""
    table = fact.array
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


def assume_in_arm(region: ControlFlowRegion, fact: array_facts.ArrayFact) -> None:
    """Declare ``fact`` on every nested SDFG of ``region`` (the guarded arm) that takes the whole table under the same
    symbol names: those SDFGs run only where the check passed, so the dependence tests and the WCR revert in them read
    the fact as declared."""
    declared = symbolic.DataFact(fact.kind, fact.lo, fact.hi, width=fact.width)
    for state in array_facts.states_of(region):
        for node in state.nodes():
            if not isinstance(node, nodes.NestedSDFG):
                continue
            inner = node.sdfg
            edges = [e for e in state.in_edges(node) if e.dst_conn and e.data.data == fact.array]
            if len(edges) != 1 or edges[0].dst_conn not in inner.arrays or inner.arrays[edges[0].dst_conn].transient:
                continue
            outer = state.sdfg.arrays[fact.array]
            if edges[0].data.subset.num_elements() != outer.total_size:
                continue
            if any(str(node.symbol_mapping.get(n, "")) != n for n in declared.names()):
                continue
            inner.add_data_assumption(edges[0].dst_conn, declared)


@explicit_cf_compatible
class GuardDisjointSegments(ppl.Pass):
    """Version every loop the solver proves conflict-free under a ``DISJOINT_SEGMENTS`` hypothesis on its run-time
    check; the parallel arm lifts with the segment-owned container's conflicts waived (owner-computes, no WCR)."""

    CATEGORY: str = "Parallelization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> set[type[ppl.Pass] | ppl.Pass]:
        return set()

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: how many loops were versioned, or ``None`` if none were."""
        # avoid an import cycle
        from dace.transformation.passes.parallelization.parallelize_loops import ParallelizeLoops

        versioned = 0
        loops = [
            region
            for sd in sdfg.all_sdfgs_recursive()
            for region in sd.all_control_flow_regions()
            if isinstance(region, LoopRegion) and region.loop_variable and not region.pinned_sequential
        ]
        for loop in loops:
            probe = LoopLift()
            if ParallelizeLoops().accepts(loop, probe):
                continue
            refusal = probe.last_refusal
            if refusal is None or refusal.container is None or refusal.kind not in WRITE_REFUSALS:
                continue
            name = refusal.container
            contract = frozenset({name})
            lift = LoopLift()
            lift.contract_arrays = lift.contract_reads = contract
            if not ParallelizeLoops().accepts(loop, lift):
                continue
            hypotheses = array_facts.segment_hypotheses(loop.sdfg, loop, name)
            fact = next(
                (f for f in hypotheses if array_facts.conflict_free_under_facts(loop.sdfg, loop, name, assumed=[f])),
                None,
            )
            if fact is None:
                continue

            def parallelize(par_loop: LoopRegion, par_region: ControlFlowRegion, owner: SDFG) -> None:
                del owner
                if ParallelizeLoops(propagate=False).parallelize_loop(
                    par_loop.sdfg, par_loop, contract_arrays=contract, contract_reads=contract
                ):
                    assume_in_arm(par_region, fact)

            condition = add_segment_check(loop.sdfg, check_host(loop, fact), fact)
            # Unpinned: overlapping segments still map, with atomic updates
            specialize_loop_under_condition(loop, condition, parallelize, pin=False)
            versioned += 1
        return versioned or None
