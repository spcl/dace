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

import ast
import copy
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple

import sympy

from dace import SDFG, InterstateEdge, Memlet, dtypes, properties, subsets, symbolic
from dace.ordered import OrderedSet
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, ControlFlowRegion, LoopRegion, SDFGState, SymbolResolver
from dace.sdfg.tasklet_utils import tasklet_assignment
from dace.sdfg.utils import innermost_loop
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow.wcr_conversion import read_only_outward
from dace.transformation.interstate import loop_to_map
from dace.transformation.interstate.condition_fusion import ConditionFusion
from dace.transformation.interstate.loop_to_map import LoopLift, LoopToMap, Refusal
from dace.transformation.passes.analysis import array_facts, loop_analysis
from dace.transformation.passes.loop_specialization import label_arm, specialize_loop_under_condition
from dace.transformation.passes.loop_to_reduce import only_read_modify_written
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
    #: The class lines of the versioned arms, or ``None`` for the generic guarded/fallback wording.
    labels: Callable[[LoopRegion, SDFG], tuple[str, str] | None] | None = None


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


#: Why the corner loop of an interchanged nest stays a loop.
PINNED_BY = (
    "InjectiveColumnScatters: each pass of this loop scatters through one column of {idx}, whose entries are "
    "distinct, so its inner map stores without atomics; two passes may meet, so they run in order"
)


def corner_nest(outer: LoopRegion) -> LoopRegion | None:
    """Return the independent short inner loop that may run outside after an interchange."""
    blocks = outer.nodes()
    if len(blocks) != 1 or not isinstance(blocks[0], LoopRegion) or not blocks[0].loop_variable:
        return None
    inner = blocks[0]
    if inner.loop_condition is None or outer.loop_condition is None:
        return None
    header = {*inner.init_statement.get_free_symbols(), *inner.loop_condition.get_free_symbols()}
    if outer.loop_variable in header | inner.update_statement.get_free_symbols():
        return None
    start, end = loop_analysis.get_init_assignment(inner), loop_analysis.get_loop_end(inner)
    if start is None or end is None or loop_analysis.get_loop_stride(inner) != 1:
        return None
    if not symbolic.is_small_extent(end - start + 1, inner.sdfg.facts()):
        return None
    return inner


def interchange(outer: LoopRegion, inner: LoopRegion) -> None:
    """Swap the headers of the perfect nest ``outer``/``inner``; the body stays where it is."""
    outer.loop_variable, inner.loop_variable = inner.loop_variable, outer.loop_variable
    outer.init_statement, inner.init_statement = inner.init_statement, outer.init_statement
    outer.loop_condition, inner.loop_condition = inner.loop_condition, outer.loop_condition
    outer.update_statement, inner.update_statement = inner.update_statement, outer.update_statement
    outer.inverted, inner.inverted = inner.inverted, outer.inverted
    outer.update_before_condition, inner.update_before_condition = (
        inner.update_before_condition,
        outer.update_before_condition,
    )


def scattered(outer: LoopRegion) -> str | None:
    """Return the one WCR container whose commuting reduction makes interchange legal."""
    # avoid an import cycle (parallelize_loops reaches versioning through the pipeline)
    from dace.transformation.passes.parallelization.parallelize_loops import rescuing_wcr

    names = rescuing_wcr(
        outer, lambda r: r.kind is Refusal.NON_UNIQUE_WRITE and only_read_modify_written(outer, r.container)
    )
    return next(iter(names)) if names is not None and len(names) == 1 else None


def column_tables(sdfg: SDFG, loop: LoopRegion) -> list[str]:
    """The two-dimensional integer inputs ``loop`` reads that nothing writes: the candidate ``idx``."""
    reads = loop.read_and_write_sets()[0]
    return [
        name
        for name in sorted(reads)
        if (desc := sdfg.arrays.get(name)) is not None
        and not desc.transient
        and len(desc.shape) == 2
        and desc.dtype in dtypes.INTEGER_TYPES
        and read_only_outward(sdfg, name)
    ]


def increasing_columns_check(sdfg: SDFG, before: ControlFlowBlock, idx: str) -> str:
    """Count non-increasing column pairs before ``before``; return the count symbol."""
    rows, cols = sdfg.arrays[idx].shape
    count = sdfg.find_new_symbol(f"{idx}_column_repeats")
    sdfg.add_symbol(count, dtypes.int64)
    total = sdfg.add_array(f"{count}_total", [1], dtypes.int64, transient=True, find_new_name=True)[0]
    region = before.parent_graph
    scan = region.add_state_before(
        before, f"{count}_check", is_start_block=region.start_block is before, assignments={count: f"{total}[0]"}
    )
    zero = region.add_state_before(scan, f"{count}_zero", is_start_block=region.start_block is scan)
    init = zero.add_tasklet(f"{count}_zero", {}, {"__out": None}, "__out = 0")
    zero.add_edge(init, "__out", zero.add_write(total), None, Memlet(f"{total}[0]"))
    # One flat dimension: a GPU grid caps its y extent at 65535, below a row count of size L
    flat = f"{count}_k"
    row, col = f"{flat} // {cols}", f"{flat} % {cols}"
    entry, exit_ = scan.add_map(f"{count}_scan", {flat: f"0:({rows} - 1) * {cols}"})
    entry.specialization_hint = (
        f"runtime check: one pass over {idx} (O(n)) counts into {count} the positions where a column of {idx} does "
        f"not increase; the corner loops after it branch on {count}"
    )
    step = scan.add_tasklet(
        f"{count}_step", {"__lo": None, "__hi": None}, {"__out": None}, "__out = 1 if __hi <= __lo else 0"
    )
    source = scan.add_read(idx)
    scan.add_memlet_path(source, entry, step, dst_conn="__lo", memlet=Memlet(f"{idx}[{row}, {col}]"))
    scan.add_memlet_path(source, entry, step, dst_conn="__hi", memlet=Memlet(f"{idx}[{row} + 1, {col}]"))
    scan.add_memlet_path(
        step, exit_, scan.add_write(total), src_conn="__out", memlet=Memlet(f"{total}[0]", wcr="lambda a, b: a + b")
    )
    return count


def fold_into_previous(conditional: ConditionalBlock) -> None:
    """Join equal-check neighboring conditionals arm by arm, keeping their nests fusable."""
    region = conditional.parent_graph
    edges = region.in_edges(conditional)
    if len(edges) != 1 or not isinstance(edges[0].src, ConditionalBlock):
        return
    link, previous = edges[0].data, edges[0].src
    if region.out_degree(previous) != 1 or not link.is_unconditional() or link.assignments:
        return
    if len(previous.branches) != 2 or len(conditional.branches) != 2:
        return
    (check, parallel), (otherwise, fallback) = previous.branches
    (next_check, next_parallel), (next_otherwise, next_fallback) = conditional.branches
    if otherwise is not None or next_otherwise is not None:
        return
    if not ConditionFusion.conditions_are_equal(check, next_check):
        return
    if len(parallel.sink_nodes()) != 1 or len(fallback.sink_nodes()) != 1:
        return
    ConditionFusion.splice_after(parallel, next_parallel, InterstateEdge())
    ConditionFusion.splice_after(fallback, next_fallback, InterstateEdge())
    for edge in region.out_edges(conditional):
        region.add_edge(previous, edge.dst, edge.data)
    region.remove_node(conditional)


def pin_corner_loop(outer: LoopRegion, idx: str) -> None:
    """Pin the corner loop outside, with the premise that lets its element map store without atomics."""
    outer.pinned_sequential = True
    outer.pinned_by = PINNED_BY.format(idx=idx)


def column_declared(loop: LoopRegion) -> bool:
    """Map and pin a declared conflict-free corner nest; return whether it mapped."""
    inner = corner_nest(loop)
    if inner is None or scattered(loop) is None:
        return False
    interchange(loop, inner)
    # avoid an import cycle (parallelize_loops reaches versioning through the pipeline)
    from dace.transformation.passes.parallelization.parallelize_loops import parallelize_loop

    if not parallelize_loop(loop.sdfg, inner):
        interchange(loop, inner)
        return False
    pin_corner_loop(loop, ", ".join(column_tables(loop.sdfg, loop)))
    return True


def column_guarded(loop: LoopRegion, inner: LoopRegion, name: str) -> str | None:
    """Return the first table whose injective columns prove ``inner`` conflict-free."""
    # avoid an import cycle (parallelize_loops reaches versioning through the pipeline)
    from dace.transformation.passes.parallelization.parallelize_loops import loop_parallelizes

    for idx in column_tables(loop.sdfg, loop):
        checked = symbolic.Premise(
            FactKind.COLUMN_INJECTIVE, source=symbolic.PremiseSource.INFERRED, origin="runtime check"
        )
        if array_facts.conflict_free_under_facts(loop.sdfg, inner, name, assumed=[(idx, checked)]) is None:
            continue
        probe = LoopToMap()
        probe.contract_arrays = frozenset({name})
        if not loop_parallelizes(inner, probe):
            continue
        return idx
    return None


def column_hypothesis(loop: LoopRegion, sdfg: SDFG) -> list[Fact] | None:
    """Return the column-injective premise for a corner scatter, if one is provable."""
    inner = corner_nest(loop)
    if inner is None or scattered(loop) is None:
        return None
    # The element loop maps only inside the corner loop: probe it interchanged, then swap back.
    interchange(loop, inner)
    try:
        name = scattered(loop)
        if name is None:
            return None
        idx = column_guarded(loop, inner, name)
        if idx is None:
            return None
        checked = symbolic.Premise(
            FactKind.COLUMN_INJECTIVE, source=symbolic.PremiseSource.INFERRED, origin="runtime check"
        )
        return [(idx, checked)]
    finally:
        interchange(loop, inner)


def column_check(loop: LoopRegion, sdfg: SDFG) -> str | None:
    """Build the column-increase check for the table selected by :func:`column_hypothesis`."""
    assumed = column_hypothesis(loop, sdfg)
    if not assumed:
        return None
    idx = assumed[0][0]
    host = assumption_host(loop, {idx}, set())
    return f"{increasing_columns_check(sdfg, host, idx)} == 0"


def column_rewrite(par_loop: LoopRegion, owner: SDFG) -> bool:
    """Interchange, parallelize and pin the true-branch corner clone; return whether it lifted."""
    # avoid an import cycle (parallelize_loops reaches versioning through the pipeline)
    from dace.transformation.passes.parallelization.parallelize_loops import parallelize_loop

    inner = corner_nest(par_loop)
    if inner is None:
        return False
    name = scattered(par_loop)
    if name is None:
        return False
    interchange(par_loop, inner)
    idx = column_guarded(par_loop, inner, name)
    if idx is None:
        interchange(par_loop, inner)
        return False
    if not parallelize_loop(owner, inner, contract_arrays=frozenset({name})):
        return False
    pin_corner_loop(par_loop, idx)
    # The element body runs only on this arm, where the check held: there it assumes the columns distinct
    for state in par_loop.nodes():
        for node in state.nodes() if isinstance(state, SDFGState) else ():
            if isinstance(node, nodes.NestedSDFG) and idx in node.in_connectors:
                node.sdfg.add_data_assumption(idx, symbolic.Premise(FactKind.COLUMN_INJECTIVE))
    return True


#: Corner scatters version on increasing index columns; declared facts map without a check.
COLUMN_INJECTIVE_ROW = Contract(
    name="injective_columns",
    fact=FactKind.COLUMN_INJECTIVE,
    hypothesis=column_hypothesis,
    check=column_check,
    rewrite=column_rewrite,
)

#: What a lifted segment loop is: accesses to written arrays stay in ``[var]``/``[pointer[var], pointer[var + 1])``.
SEGMENT_HINT = (
    "parallel -- segment-confined: iteration {var} accesses the arrays the loop writes only at [{var}] or inside "
    "[{pointer}[{var}], {pointer}[{var} + 1]), and the checks before the loop found {checked}"
)

#: The in-order arm: what failed, and why the order then matters.
SEGMENT_FALLBACK = (
    "sequential -- a check before the loop found one of {checked} violated: iterations may touch each other's "
    "segments, so this arm keeps the order"
)


def checked_facts(var: str, proof: "Proof", declared: frozenset[str] = frozenset()) -> str:
    """Every data fact the entry checks of ``proof`` test; the ``declared`` pointers' order is assumed, not checked."""
    checked = [
        f"{pointer} is nondecreasing" + (" (declared)" if pointer in declared else "")
        for pointer in sorted(OrderedSet([proof.pointer, *proof.secondary]))
    ]
    checked += [
        f"{array}[{rows}[{var}] .. {rows}[{var} + 1]] lies inside the segment"
        for array, rows in sorted(proof.index_facts)
    ]
    checked += [
        f"the {array} entries of each member's {rows} row lie inside the segment"
        for array, rows in sorted(proof.csr_facts)
    ]
    return ", ".join(checked)


def load(text: str) -> tuple[str, str] | None:
    """``(array, index)`` of an assignment value that is one subscript load ``A[index]``, else ``None``."""
    try:
        expr = ast.parse(text.strip(), mode="eval").body
    except SyntaxError:
        return None
    if isinstance(expr, ast.Subscript) and isinstance(expr.value, ast.Name) and not isinstance(expr.slice, ast.Tuple):
        return expr.value.id, ast.unparse(expr.slice)
    return None


def without(expr, name: str) -> str | None:
    """``expr - name`` as text (subtracting the symbol ``expr`` holds, so it cancels), else ``None``."""
    symbol = next((s for s in expr.free_symbols if str(s) == name), None)
    return None if symbol is None else str(symbolic.simplify(expr - symbol))


def offset_from(index: str, var: str) -> int | None:
    """``k`` when ``index`` is ``var + k``, else ``None`` (also for a comparison value, which has no difference)."""
    try:
        return int(symbolic.simplify(symbolic.pystr_to_symbolic(index) - symbolic.pystr_to_symbolic(var)))
    except (TypeError, ValueError):
        return None


class WorklistWrite(NamedTuple):
    """A write ``array[base + n]`` (or ``array[base + j]``, ``j < n``) with ``n`` the bounding counter."""

    state: SDFGState
    edge: Any
    array: str
    counter: str
    index: Any


class Range(NamedTuple):
    """An inner loop's iteration range, classified."""

    kind: str  # "segment", "row", "worklist", or "other"
    source: str  # the pointer array (segment / row), or the bounding counter (worklist)
    member: str | None  # the member a row range belongs to


class Proof(NamedTuple):
    """What the entry guard checks for a confined loop."""

    pointer: str  # the component pointer array: iteration c owns pointer[c] .. pointer[c + 1]
    secondary: set[str]  # further pointer arrays whose segments index arrays are read over
    index_facts: set[tuple[str, str]]  # (A, Q): A[Q[c] : Q[c + 1]] lies in the component
    csr_facts: set[tuple[str, str]]  # (A, R): A[R[s] : R[s + 1]] lies in the component for every member s


class SegmentLoop:
    """The analysis of one candidate loop; :meth:`prove` returns the :class:`Proof` or ``None``."""

    def __init__(self, sdfg: SDFG, loop: LoopRegion):
        self.sdfg, self.loop, self.var = sdfg, loop, loop.loop_variable
        self.assignments: dict[str, list[str]] = {}
        self.assigned_in: dict[str, list[ControlFlowRegion]] = {}
        for edge in loop.all_interstate_edges():
            for name, value in edge.data.assignments.items():
                self.assignments.setdefault(name, []).append(value)
                self.assigned_in.setdefault(name, []).append(edge.src.parent_graph)

    def resolve(self, expr, region: ControlFlowRegion):
        """``expr`` with symbols bound once in ``region`` to load-free expressions substituted."""
        for symbol in list(expr.free_symbols):
            name = str(symbol)
            values = self.assignments.get(name, [])
            if len(values) != 1 or self.assigned_in[name][0] is not region or load(values[0]) is not None:
                continue
            if "[" in values[0]:
                continue
            expr = expr.subs(symbol, symbolic.pystr_to_symbolic(values[0]))
        return symbolic.simplify(expr)

    # --- symbols --------------------------------------------------------------------------------------------

    def pointer_binding(self, symbol: str) -> tuple[str, int] | None:
        """``(P, k)`` when ``symbol`` is bound once, to ``P[var + k]``."""
        values = self.assignments.get(symbol, [])
        if len(values) != 1 or (loaded := load(values[0])) is None:
            return None
        offset = offset_from(loaded[1], self.var)
        return (loaded[0], offset) if offset in (0, 1) else None

    def counters(self) -> set[str]:
        """Symbols every assignment of which is ``0`` or ``itself + 1``."""
        return {
            name
            for name, values in self.assignments.items()
            if all(v.strip() in ("0", "(0)") or offset_from(v, name) == 1 for v in values)
            and any(offset_from(v, name) == 1 for v in values)
        }

    def ranges(self, members: set[str], counters: set[str]) -> dict[str, Range]:
        """Every inner loop's variable, with its range classified."""
        classified = {}
        for region in self.loop.all_control_flow_regions():
            if region is self.loop or not isinstance(region, LoopRegion):
                continue
            start = loop_analysis.get_init_assignment(region)
            end = loop_analysis.get_loop_end(region)
            stride = loop_analysis.get_loop_stride(region)
            kind = Range("other", "", None)
            if start is not None and end is not None and stride == 1:
                low = str(start)
                count = self.resolve(symbolic.simplify(end + 1), region.parent_graph)
                # A loop from 0 is empty either way: the closed form of a counter guards its own zero-trip case
                if low == "0" and isinstance(count, sympy.Max) and 0 in count.args:
                    count = sympy.Max(*(arg for arg in count.args if arg != 0))
                high = str(count)
                low_ptr, high_ptr = self.pointer_binding(low), self.pointer_binding(high)
                if low_ptr and high_ptr and low_ptr[0] == high_ptr[0] and (low_ptr[1], high_ptr[1]) == (0, 1):
                    kind = Range("segment", low_ptr[0], None)
                elif low == "0" and high in counters:
                    kind = Range("worklist", high, None)
                else:
                    row = self.row_range(low, high, members)
                    if row is not None:
                        kind = Range("row", *row)
            classified[region.loop_variable] = kind
        return classified

    def row_range(self, low: str, high: str, members: set[str]) -> tuple[str, str] | None:
        """``(R, m)`` when ``low`` is bound to ``R[m]`` and ``high`` to ``R[m + 1]`` for a member ``m``."""
        lows, highs = self.assignments.get(low, []), self.assignments.get(high, [])
        if len(lows) != 1 or len(highs) != 1:
            return None
        lo, hi = load(lows[0]), load(highs[0])
        if lo is None or hi is None or lo[0] != hi[0] or lo[1] not in members:
            return None
        return (lo[0], lo[1]) if offset_from(hi[1], lo[1]) == 1 else None

    # --- containers -----------------------------------------------------------------------------------------

    def states(self) -> list[SDFGState]:
        return [b for b in self.loop.all_control_flow_blocks() if isinstance(b, SDFGState)]

    def worklist_writes(self, counters: set[str], ranges: dict[str, "Range"]) -> list[WorklistWrite]:
        """Every write ``W[base + n]`` for a counter ``n`` (or ``W[base + j]``, ``j`` below ``n``)."""
        found = []
        for state in self.states():
            for edge in state.edges():
                if not isinstance(edge.dst, nodes.AccessNode) or edge.data.is_empty():
                    continue
                written = edge.data.get_dst_subset(edge, state)
                if written is None or len(written) != 1 or written.num_elements() != 1:
                    continue
                index = self.resolve(written[0][0], state.parent_graph)
                for symbol in map(str, index.free_symbols):
                    binding = self.pointer_binding(symbol)
                    if not binding or binding[1] != 0:
                        continue
                    rest = without(index, symbol)
                    if rest in counters:
                        found.append(WorklistWrite(state, edge, edge.dst.data, rest, index))
                    elif rest in ranges and ranges[rest].kind == "worklist":
                        found.append(WorklistWrite(state, edge, edge.dst.data, ranges[rest].source, index))
        return found

    # --- the proof ------------------------------------------------------------------------------------------

    def prove(self) -> Proof | None:
        if loop_analysis.get_init_assignment(self.loop) != 0 or loop_analysis.get_loop_stride(self.loop) != 1:
            return None
        if any(isinstance(n, nodes.NestedSDFG) for state in self.states() for n in state.nodes()):
            return None
        counters = self.counters()
        worklist_writes = self.worklist_writes(counters, self.ranges(set(), counters))
        pointer = self.worklist_pointer(worklist_writes)
        if pointer is None:
            return None
        worklists = {write.array for write in worklist_writes}
        base_symbols = {s for s in self.assignments if self.pointer_binding(s) == (pointer, 0)}
        members, index_facts, csr_facts = self.member_symbols(counters, worklists, base_symbols)
        ranges = self.ranges(members, counters)

        if not self.accesses_confined(members, counters, worklists, base_symbols, ranges):
            return None
        if not self.worklists_store_members(worklist_writes, members):
            return None
        bounded = self.bounded_counters(counters, ranges, members)
        if any(write.counter not in bounded for write in worklist_writes):
            return None
        return Proof(pointer, {fact[1] for fact in index_facts}, index_facts, csr_facts)

    def worklist_pointer(self, worklist_writes) -> str | None:
        """The one pointer array every worklist write is indexed from, at offset 0."""
        bases = {
            binding[0]
            for write in worklist_writes
            for symbol in map(str, write.index.free_symbols)
            if (binding := self.pointer_binding(symbol)) and binding[1] == 0
        }
        return bases.pop() if len(bases) == 1 else None

    def member_symbols(self, counters, worklists, base_symbols) -> tuple[set[str], set, set]:
        """The symbols loaded from the segment, as a fixed point over their loads, with the index and CSR facts."""
        members: set[str] = set()
        index_facts: set[tuple[str, str]] = set()
        csr_facts: set[tuple[str, str]] = set()
        changed = True
        while changed:
            changed = False
            ranges = self.ranges(members, counters)
            for name, values in self.assignments.items():
                if name in members or len(values) != 1 or (loaded := load(values[0])) is None:
                    continue
                array, index = loaded
                kind = ranges.get(index)
                if kind and kind.kind == "segment":
                    index_facts.add((array, kind.source))
                elif kind and kind.kind == "row":
                    csr_facts.add((array, kind.source))
                elif array in worklists and any(
                    (rest := without(symbolic.pystr_to_symbolic(index), base)) in ranges
                    and ranges[rest].kind == "worklist"
                    for base in base_symbols
                ):
                    pass
                else:
                    continue
                members.add(name)
                changed = True
        return members, index_facts, csr_facts

    def accesses_confined(self, members, counters, worklists, base_symbols, ranges) -> bool:
        """Whether every access to a container the loop writes is confined to the iteration's segment."""
        written = {node.data for state in self.states() for node in state.data_nodes() if state.in_degree(node) > 0}
        for state in self.states():
            for edge in state.edges():
                if edge.data.is_empty():
                    continue
                if isinstance(edge.src, nodes.AccessNode) and isinstance(edge.dst, nodes.AccessNode):
                    accesses = [
                        (edge.src.data, edge.data.get_src_subset(edge, state)),
                        (edge.dst.data, edge.data.get_dst_subset(edge, state)),
                    ]
                else:
                    accesses = [(edge.data.data, edge.data.subset)]
                for name, subset in accesses:
                    if name is None or name not in written:
                        continue
                    desc = self.sdfg.arrays[name]
                    if desc.transient and desc.total_size == 1:
                        if any(
                            n.data == name
                            for st in self.sdfg.states()
                            if st not in self.states()
                            for n in st.data_nodes()
                        ):
                            return False
                        continue
                    if subset is None or len(subset) != 1 or subset.num_elements() != 1:
                        return False
                    index = self.resolve(subset[0][0], state.parent_graph)
                    text = str(index)
                    if text in members or text == self.var:
                        continue
                    if name in worklists and any(
                        without(index, base) in counters
                        or ranges.get(without(index, base) or "", Range("", "", None)).kind == "worklist"
                        for base in base_symbols
                    ):
                        continue
                    return False
        return True

    def worklists_store_members(self, worklist_writes, members) -> bool:
        """Whether every worklist write stores a member: a tasklet ``out = x`` for a member symbol ``x``."""
        for write in worklist_writes:
            tasklet = write.edge.src
            if not isinstance(tasklet, nodes.Tasklet) or write.state.in_degree(tasklet) > 0:
                return False
            assign = tasklet_assignment(tasklet)
            if assign is None or not isinstance(assign.value, ast.Name):
                return False
            if assign.value.id not in members:
                return False
        return True

    def bounded_counters(self, counters, ranges, members) -> set[str]:
        """The counters that provably stay below the segment's width (see the module docstring)."""
        bounded = {n for n in counters if self.deduplicated(n, members)}
        changed = True
        while changed:
            changed = False
            for counter in counters - bounded:
                if self.one_per_trip(counter, ranges, bounded):
                    bounded.add(counter)
                    changed = True
        return bounded

    def increments(self, counter: str):
        return [
            edge
            for edge in self.loop.all_interstate_edges()
            if offset_from(edge.data.assignments.get(counter, "_"), counter) == 1
        ]

    def deduplicated(self, counter: str, members: set[str]) -> bool:
        """Every increment of ``counter`` sits in an arm guarded by ``flag[x] == 0`` that also sets ``flag[x]``,
        and no flag is cleared between the counter's reset and the increment."""
        flags = set()
        for edge in self.increments(counter):
            arm = edge.src.parent_graph
            block = arm.parent_graph if arm is not None else None
            if not isinstance(block, ConditionalBlock):
                return False
            condition = next((c for c, branch in block.branches if branch is arm), None)
            flag = self.cleared_flag_test(block, condition, members)
            if flag is None or not self.arm_sets(arm, flag, members):
                return False
            flags.add(flag)
        for flag in flags:
            if not self.clears_precede_resets(counter, flag):
                return False
        return True

    def cleared_flag_test(self, block: ConditionalBlock, condition, members) -> str | None:
        """The flag array ``F`` when ``condition`` is ``f == 0`` and ``f`` is loaded from ``F[x]`` for a member."""
        if condition is None:
            return None
        try:
            expr = ast.parse(condition.as_string, mode="eval").body
        except SyntaxError:
            return None
        if not isinstance(expr, ast.Compare) or not isinstance(expr.ops[0], ast.Eq):
            return None
        if not isinstance(expr.left, ast.Name) or not isinstance(expr.comparators[0], ast.Constant):
            return None
        if expr.comparators[0].value != 0:
            return None
        scalar = expr.left.id
        for state in self.states():
            for node in state.data_nodes():
                if node.data != scalar:
                    continue
                for in_edge in state.in_edges(node):
                    writer = in_edge.src
                    if isinstance(writer, nodes.AccessNode):  # a copy ``F[x] -> f``
                        loaded = in_edge.data.get_src_subset(in_edge, state)
                        if loaded is not None and str(loaded[0][0]) in members:
                            return writer.data
                    for read in state.in_edges(writer) if isinstance(writer, nodes.Tasklet) else []:
                        if read.data.data and str(read.data.subset[0][0]) in members:
                            return read.data.data
        return None

    def arm_sets(self, arm: ControlFlowRegion, flag: str, members: set[str]) -> bool:
        """Whether ``arm`` writes a nonzero constant to ``flag[x]`` for a member ``x``."""
        for state in (b for b in arm.all_control_flow_blocks() if isinstance(b, SDFGState)):
            for edge in state.edges():
                if edge.data.data != flag or not isinstance(edge.dst, nodes.AccessNode):
                    continue
                if str(edge.data.subset[0][0]) not in members or not isinstance(edge.src, nodes.Tasklet):
                    continue
                value = constant_written(edge.src)
                if value is not None and value != 0:
                    return True
        return False

    def flag_clears(self, flag: str) -> list[SDFGState]:
        """The states that write zero to ``flag``."""
        return [
            state
            for state in self.states()
            for edge in state.edges()
            if edge.data.data == flag
            and isinstance(edge.dst, nodes.AccessNode)
            and isinstance(edge.src, nodes.Tasklet)
            and constant_written(edge.src) == 0
        ]

    def clears_precede_resets(self, counter: str, flag: str | None) -> bool:
        """In the nearest region holding both, every increment follows a reset with no ``flag`` clear between."""
        resets = [
            e
            for e in self.loop.all_interstate_edges()
            if counter in e.data.assignments and e.data.assignments[counter].strip() in ("0", "(0)")
        ]
        clears = self.flag_clears(flag) if flag is not None else []
        for increment in self.increments(counter):
            region, reset, block = None, None, increment.src.parent_graph
            while block is not None and reset is None:
                own = [e for e in resets if e in block.edges()]
                if own:
                    region, reset = block, own[0]
                block = block.parent_graph
            if region is None:
                return False
            order = sequential_order(region)
            if order is None:
                return False
            start = order[top_block(reset.dst, region)]
            here = order[top_block(increment.src, region)]
            if here < start:
                return False
            for clear in clears:
                parent = clear.parent_graph
                while parent is not None and parent is not region:
                    parent = parent.parent_graph
                if parent is region:
                    position = order[top_block(clear, region)]
                    if start <= position <= here:
                        return False
        return True

    def one_per_trip(self, counter: str, ranges, bounded: set[str]) -> bool:
        """All increments sit once per trip in one bounded worklist loop, after a reset of the counter."""
        increments = self.increments(counter)
        if not increments:
            return False
        loops = {innermost_loop(edge.src) for edge in increments}
        if len(loops) != 1:
            return False
        loop = loops.pop()
        if loop is None or loop is self.loop:
            return False
        kind = ranges.get(loop.loop_variable)
        if kind is None or kind.kind != "worklist" or kind.source not in bounded:
            return False
        # One increment per trip: no increment inside a loop nested in this one, and no path through two of them.
        if len(increments) != 1 or innermost_loop(increments[0].src) is not loop:
            return False
        return self.clears_precede_resets(counter, None)


def constant_written(tasklet: nodes.Tasklet) -> int | None:
    """The integer constant a one-assignment tasklet writes, else ``None``."""
    try:
        body = ast.parse(tasklet.code.as_string).body
    except SyntaxError:
        return None
    if len(body) == 1 and isinstance(body[0], ast.Assign) and isinstance(body[0].value, ast.Constant):
        value = body[0].value.value
        return int(value) if isinstance(value, (int, float, bool)) else None
    return None


def top_block(block, region: ControlFlowRegion):
    """The block of ``region``'s own graph that contains ``block``."""
    while block.parent_graph is not region:
        block = block.parent_graph
    return block


def sequential_order(region: ControlFlowRegion) -> dict | None:
    """Each block's position in ``region``'s one path from start to end; ``None`` when its graph branches."""
    order = {}
    block = region.start_block
    while block is not None:
        if block in order:
            return None
        order[block] = len(order)
        successors = region.successors(block)
        if len(successors) > 1:
            return None
        block = successors[0] if successors else None
    return order if len(order) == region.number_of_nodes() else None


def declared_monotone(loop: LoopRegion, proof: Proof) -> frozenset[str]:
    """Pointers of ``proof`` declared nondecreasing over ``[0, n]``, ``n`` the trip count of ``loop``."""
    count = loop_analysis.get_loop_end(loop) + 1
    found = []
    for pointer in sorted({proof.pointer} | proof.secondary):
        for fact in array_facts.declared_facts(loop, pointer):
            if fact.kind is not symbolic.PremiseKind.NONDECREASING or fact.lo is None or fact.hi is None:
                continue
            hi, n = symbolic.equalize_symbols_across(fact.hi, count)
            if symbolic.simplify(fact.lo) == 0 and symbolic.simplify(hi - n).is_nonnegative:
                found.append(pointer)
                break
    return frozenset(found)


def add_entry_guard(sdfg: SDFG, loop: LoopRegion, proof: Proof, declared: frozenset[str] = frozenset()) -> str | None:
    """Prepend check loops for ``proof``'s facts (except ``declared`` pointers) before ``loop``; return the
    violation symbol bound on the edge into it, or ``None`` when nothing is left to check."""
    parent = loop.parent_graph
    count = str(symbolic.simplify(loop_analysis.get_loop_end(loop) + 1))
    flag, _ = sdfg.add_scalar("__seg_violation", dtypes.int64, transient=True, find_new_name=True)

    taken: set[str] = set()

    def fresh(base: str) -> str:
        # Iterators of the guard loops: bound by their loops, so reserved here rather than declared
        name, index = sdfg.find_new_symbol(base), 0
        while name in taken:
            name, index = sdfg.find_new_symbol(f"{base}_{index}"), index + 1
        taken.add(name)
        return name

    def guard_state(region: ControlFlowRegion, label: str, condition: str, reads: dict[str, str]) -> SDFGState:
        state = region.add_state(label, is_start_block=region.number_of_nodes() == 0)
        check = state.add_tasklet(
            f"check_{label}",
            {**dict.fromkeys(reads), "__seen": None},
            {"__flag": None},
            f"__flag = 1 if (__seen != 0 or ({condition})) else 0",
        )
        for connector, element in reads.items():
            array = element.split("[", 1)[0]
            state.add_edge(state.add_read(array), None, check, connector, Memlet(element))
        state.add_edge(state.add_read(flag), None, check, "__seen", Memlet(f"{flag}[0]"))
        state.add_edge(check, "__flag", state.add_write(flag), None, Memlet(f"{flag}[0]"))
        return state

    def component_loop(label: str) -> tuple[LoopRegion, str]:
        var = fresh(f"__seg_{label}")
        region = LoopRegion(f"seg_check_{label}", f"{var} < {count}", var, f"{var} = 0", f"{var} = {var} + 1")
        return region, var

    checks: list[ControlFlowRegion | SDFGState] = []
    for pointer in sorted(({proof.pointer} | proof.secondary) - declared):
        region, c = component_loop(f"monotone_{pointer}")
        guard_state(region, "monotone", "__lo > __hi", {"__lo": f"{pointer}[{c}]", "__hi": f"{pointer}[{c} + 1]"})
        checks.append(region)
    for array, secondary in sorted(proof.index_facts):
        region, c = component_loop(f"index_{array}")
        low, high, first, last = fresh("__seg_lo"), fresh("__seg_hi"), fresh("__seg_first"), fresh("__seg_last")
        entry = region.add_state("bind", is_start_block=True)
        k = fresh("__seg_k")
        inner = LoopRegion(f"seg_check_{array}_k", f"{k} < {last}", k, f"{k} = {first}", f"{k} = {k} + 1")
        region.add_node(inner)
        region.add_edge(
            entry,
            inner,
            InterstateEdge(
                assignments={
                    low: f"{proof.pointer}[{c}]",
                    high: f"{proof.pointer}[{c} + 1]",
                    first: f"{secondary}[{c}]",
                    last: f"{secondary}[{c} + 1]",
                }
            ),
        )
        guard_state(inner, "member", f"__x < {low} or __x >= {high}", {"__x": f"{array}[{k}]"})
        checks.append(region)
    for array, rows in sorted(proof.csr_facts):
        region, c = component_loop(f"csr_{array}")
        low, high = fresh("__seg_lo"), fresh("__seg_hi")
        entry = region.add_state("bind", is_start_block=True)
        s = fresh("__seg_s")
        members = LoopRegion(f"seg_check_{array}_s", f"{s} < {high}", s, f"{s} = {low}", f"{s} = {s} + 1")
        region.add_node(members)
        region.add_edge(
            entry,
            members,
            InterstateEdge(assignments={low: f"{proof.pointer}[{c}]", high: f"{proof.pointer}[{c} + 1]"}),
        )
        first, last, e = fresh("__seg_first"), fresh("__seg_last"), fresh("__seg_e")
        row_entry = members.add_state("bind_row", is_start_block=True)
        edges = LoopRegion(f"seg_check_{array}_e", f"{e} < {last}", e, f"{e} = {first}", f"{e} = {e} + 1")
        members.add_node(edges)
        members.add_edge(
            row_entry, edges, InterstateEdge(assignments={first: f"{rows}[{s}]", last: f"{rows}[{s} + 1]"})
        )
        guard_state(edges, "member", f"__x < {low} or __x >= {high}", {"__x": f"{array}[{e}]"})
        checks.append(region)

    if not checks:
        sdfg.remove_data(flag)
        return None
    # The flag starts clear; the checks follow, then the loop.
    clear = SDFGState(f"seg_check_clear_{loop.label}", sdfg=sdfg)
    reset = clear.add_tasklet("clear_violation", {}, {"__flag": None}, "__flag = 0")
    clear.add_edge(reset, "__flag", clear.add_write(flag), None, Memlet(f"{flag}[0]"))
    checks.insert(0, clear)
    predecessors = list(parent.in_edges(loop))
    # Before the first check joins ``parent``: with two source blocks the start block is ambiguous.
    was_start = parent.start_block is loop
    previous = None
    for region in checks:
        parent.add_node(region)
        if previous is None:
            for edge in predecessors:
                parent.add_edge(edge.src, region, copy.deepcopy(edge.data))
                parent.remove_edge(edge)
            if was_start:
                parent.start_block = parent.node_id(region)
        else:
            parent.add_edge(previous, region, InterstateEdge())
        previous = region
    violation = sdfg.find_new_symbol("__seg_violations")
    sdfg.add_symbol(violation, dtypes.int64)
    parent.add_edge(previous, loop, InterstateEdge(assignments={violation: flag}))
    return violation


def segment_confined_case(loop: LoopRegion) -> tuple[Proof, frozenset[str]] | None:
    """``(proof, declared pointers)`` when the top-level loop is segment-confined; the member walked top SDFGs only."""
    if loop.sdfg.parent_sdfg is not None:
        return None
    proof = SegmentLoop(loop.sdfg, loop).prove()
    return (proof, declared_monotone(loop, proof)) if proof is not None else None


def segment_hypothesis(loop: LoopRegion, sdfg: SDFG) -> list[Fact] | None:
    """``[]`` when segment-confined behind run-time checks, ``None`` otherwise (all-declared lift in ``apply_pass``)."""
    del sdfg
    cased = segment_confined_case(loop)
    if cased is None:
        return None
    proof, declared = cased
    needed = bool((({proof.pointer} | proof.secondary) - declared) or proof.index_facts or proof.csr_facts)
    return [] if needed else None


def segment_check(loop: LoopRegion, sdfg: SDFG) -> str | None:
    """Build the entry guard before ``loop`` for its confinement proof; return the violation condition."""
    del sdfg
    cased = segment_confined_case(loop)
    if cased is None:
        return None
    proof, declared = cased
    violation = add_entry_guard(loop.sdfg, loop, proof, declared)
    return f"{violation} == 0" if violation is not None else None


def segment_labels(loop: LoopRegion, sdfg: SDFG) -> tuple[str, str] | None:
    """The segment hint and fallback lines for ``loop``'s arms; ``None`` when it is not segment-confined."""
    del sdfg
    cased = segment_confined_case(loop)
    var = loop.loop_variable
    if cased is None or var is None:
        return None
    proof, declared = cased
    checked = checked_facts(var, proof, declared)
    return (
        SEGMENT_HINT.format(var=var, pointer=proof.pointer, checked=checked),
        SEGMENT_FALLBACK.format(checked=checked),
    )


def segment_rewrite(par_loop: LoopRegion, owner: SDFG) -> bool:
    """Lift the clone proven; pin the fallback the framework leaves unpinned (the member used ``pin=True``)."""
    # avoid an import cycle (parallelize_loops reaches versioning through the pipeline)
    from dace.transformation.passes.parallelization.parallelize_loops import parallelize_loop

    conditional = par_loop.parent_graph.parent_graph
    if isinstance(conditional, ConditionalBlock) and len(conditional.branches) == 2:
        fallback = conditional.branches[1][1].nodes()[0]
        if isinstance(fallback, LoopRegion):
            fallback.pinned_sequential = True
            fallback.pinned_by = "a run-time loop specialization: it is the in-order arm for inputs its check rejects"
    return parallelize_loop(owner, par_loop, proven=True, propagate=False)


def segment_declared(loop: LoopRegion) -> bool:
    """Lift an all-declared segment-confined loop in place, hinting its new map; return whether it lifted."""
    cased = segment_confined_case(loop)
    if cased is None:
        return False
    proof, declared = cased
    if (({proof.pointer} | proof.secondary) - declared) or proof.index_facts or proof.csr_facts:
        return False
    # avoid an import cycle (parallelize_loops reaches versioning through the pipeline)
    from dace.transformation.passes.parallelization.parallelize_loops import parallelize_loop

    var = loop.loop_variable or ""
    sdfg = loop.sdfg
    before = OrderedSet(id(node) for node, parent in sdfg.all_nodes_recursive() if isinstance(node, nodes.MapEntry))
    if not parallelize_loop(sdfg, loop, proven=True, propagate=False):
        return False
    # The map this lift made, and only it; a note an earlier pass left on it stays below the class line.
    hint = SEGMENT_HINT.format(var=var, pointer=proof.pointer, checked=checked_facts(var, proof, declared))
    for node, parent in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.MapEntry) and id(node) not in before and var in node.map.params:
            label_arm(node, hint)
    return True


#: Segment-confined loops version on the entry guard checking their pointer, index and CSR facts.
SEGMENT_CONFINED_ROW = Contract(
    name="segment_confined",
    fact=FactKind.NONDECREASING,
    hypothesis=segment_hypothesis,
    check=segment_check,
    rewrite=segment_rewrite,
    labels=segment_labels,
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
    rebuilt per loop. Corner nests with declared ``COLUMN_INJECTIVE`` facts interchange without a check.
    """

    CATEGORY: str = "Parallelization"

    #: The contract rows, cheapest check first; each member pass became one row.
    contracts: tuple[Contract, ...] = (DISJOINT_SEGMENTS_ROW, COLUMN_INJECTIVE_ROW, SEGMENT_CONFINED_ROW)

    guards = properties.Property(
        dtype=bool, default=True, desc="Version behind checks; False maps declared nests only."
    )
    columns = properties.Property(dtype=bool, default=True, desc="Version corner nests on column checks.")
    disjoint = properties.Property(dtype=bool, default=True, desc="Version nests on disjointness checks.")
    segments = properties.Property(dtype=bool, default=True, desc="Version segment-confined loops behind entry guards.")

    def __init__(self, guards: bool = True, columns: bool = True, disjoint: bool = True, segments: bool = True) -> None:
        super().__init__()
        self.guards = guards
        self.columns = columns
        self.disjoint = disjoint
        self.segments = segments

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
        # Declared nests need no check, even when guards are off: corner nests interchange, all-declared
        # segment-confined loops lift in place.
        if self.columns or self.segments:
            for sd in sdfg.all_sdfgs_recursive():
                for region in list(sd.all_control_flow_regions()):
                    if not (isinstance(region, LoopRegion) and region.loop_variable and not region.pinned_sequential):
                        continue
                    loop = region
                    if not attached(loop, sd):
                        continue
                    if self.columns and column_declared(loop):
                        versioned += 1
                    elif self.segments and segment_declared(loop):
                        versioned += 1
        if not self.guards:
            return versioned or None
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
                    # Each pipeline site keeps its rows only: the corner row runs once, early.
                    if contract is COLUMN_INJECTIVE_ROW and not self.columns:
                        continue
                    if contract is DISJOINT_SEGMENTS_ROW and not self.disjoint:
                        continue
                    if contract is SEGMENT_CONFINED_ROW and not self.segments:
                        continue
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
                    conditional = specialize_loop_under_condition(
                        loop,
                        condition,
                        rewrite_callback(contract.rewrite),
                        loop.sdfg,
                        pin=False,
                        premise=assumed[0] if assumed else None,
                        labels=contract.labels(loop, loop.sdfg) if contract.labels is not None else None,
                    )
                    # Nests sharing one check stay adjacent, and fusable, on both arms.
                    if conditional is not None:
                        fold_into_previous(conditional)
                    versioned += 1
                    break
        return versioned or None
