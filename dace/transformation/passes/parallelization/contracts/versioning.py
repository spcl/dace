# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Version loops that are parallel only under a premise, one contract table.

A loop that is parallel (or simpler) only if a property of the input holds becomes
``if check: fast_version else: original``, where ``check`` is a run-time test hoisted
out of every loop and evaluated once. Every such property is a fact kind of
:class:`dace.symbolic_facts.PremiseKind`; every rewrite reads facts, never re-derives them.

One pass walks candidate loops once, tries the contracts in a fixed order, hoists each
check out of every enclosing loop that leaves its containers unchanged (O(1) checks
first) and shares one check per container among all loops that need it, then versions
through :func:`~dace.transformation.passes.loop_specialization.specialize_loop_under_condition`.
"""

import ast
import copy
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import sympy

import dace
from dace import SDFG, InterstateEdge, Memlet, data, dtypes, properties, subsets, symbolic
from dace import graphlib as nx
from dace.config import Config
from dace.cpf_lowering import LoopClass
from dace.frontend.operations import detect_reduction_type
from dace.libraries.blas.nodes.matmul import MatMul
from dace.libraries.fft.nodes.fft import FFT, IFFT
from dace.libraries.linalg.nodes.transpose import Transpose
from dace.libraries.linalg.nodes.ttranspose import TensorTranspose
from dace.ordered import OrderedSet
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import (
    BreakBlock,
    ConditionalBlock,
    ContinueBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    ReturnBlock,
    SDFGState,
    SymbolResolver,
    is_written,
)
from dace.sdfg.tasklet_utils import tasklet_assignment
from dace.sdfg.utils import innermost_loop
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow.wcr_conversion import read_only_outward
from dace.transformation.interstate import loop_to_map
from dace.transformation.interstate.condition_fusion import ConditionFusion
from dace.transformation.interstate.loop_to_map import LoopLift, LoopToMap, Refusal
from dace.transformation.passes.analysis import array_facts, loop_analysis
from dace.transformation.passes.loop_specialization import (
    accumulation,
    body_assignments,
    evaluate_before,
    invariant_host,
    label_arm,
    specialize_loop_under_condition,
)
from dace.transformation.passes.loop_to_reduce import only_read_modify_written
from dace.transformation.passes.parallelization.contracts.under_constraint import (
    CarriedDistance,
    attached,
    carried_distance,
    drop_block,
    guarded_by,
    invariant_branch_storing,
    lift_zero_stride_reduction,
    nondecreasing_check,
    pointer_check_host,
    segment_write,
    strided_targets,
    symbolic_stride_condition,
    zero_stride_symbol,
)
from dace.transformation.transformation import explicit_cf_compatible

#: A fact about a container the dependence check may assume, with its container.
Fact = array_facts.Fact
#: The premise kinds (:class:`dace.symbolic_facts.PremiseKind`).
FactKind = array_facts.FactKind


@dataclass(frozen=True)
class ContractContext:
    """What one :class:`VersionUnderPremises` walk hands a contextual row: the
    ``ParallelizeLoops`` refusals of this run (``None`` with no record), whether
    the caller assumes every guard holds, and whether reductions lift. ``cases``
    memoizes a row's per-loop verdict for the walk (hypothesis, check, labels
    and assume ask once)."""

    refusals: dict[LoopRegion, Any] | None
    assume: bool = False
    lift_reductions: bool = True
    cases: dict[int, Any] = field(default_factory=dict)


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

    #: What the row versions.
    name: str
    #: The premise kind the row versions under.
    fact: FactKind
    #: Extra facts the dependence check may assume.
    hypothesis: Callable[..., list[Fact] | None]
    #: The run-time test for the assumed facts, or ``None`` when declared only.
    check: Callable[..., str | None] | None
    #: The fast arm: lift the true-branch clone with its owner.
    rewrite: Callable[[LoopRegion, SDFG], bool]
    #: The class lines of the versioned arms, or ``None`` for the generic guarded/fallback wording.
    labels: Callable[..., tuple[str, str] | None] | None = None
    #: Pass the walk's :class:`ContractContext` as third argument to hypothesis, check, labels, assume and finalize.
    uses_context: bool = False
    #: Pin the fallback sequential.
    pin: bool = False
    #: Whether the instance assume flag may specialize this loop in place (contextual rows only).
    assume: Callable[[LoopRegion, SDFG, ContractContext], bool] | None = None
    #: Step after specialization on the emitted conditional and its condition (contextual rows only).
    finalize: Callable[[ConditionalBlock, str, SDFG, ContractContext], None] | None = None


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

    def closed_form_counter(self, name: str, counters: set[str]) -> str | None:
        """The counter ``C`` when ``name`` is assigned only ``0`` or a closed trip count over ``C`` (``C`` or
        ``Max(0, C)``, optionally added to its reset value): IV substitution replaces the per-trip increments of a
        count with that form, so a loop over the count still bounds by the counter it counts."""
        found: str | None = None
        for value in self.assignments.get(name, []):
            try:
                expr = symbolic.pystr_to_symbolic(value)
            except Exception:
                return None
            if symbolic.simplify(expr) == 0:
                continue
            gains = [symbolic.simplify(expr - symbolic.pystr_to_symbolic(name)), symbolic.simplify(expr)]
            counter = None
            for gain in gains:
                if isinstance(gain, sympy.Max):
                    args = [str(arg) for arg in gain.args if arg != 0]
                    if len(args) == 1 and args[0] in counters:
                        counter = args[0]
                elif str(gain) in counters:
                    counter = str(gain)
                if counter is not None:
                    break
            if counter is None or (found is not None and found != counter):
                return None
            found = counter
        return found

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
                elif low == "0" and (closed := self.closed_form_counter(high, counters)) is not None:
                    kind = Range("worklist", closed, None)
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
        """The counters that provably stay below the segment's width."""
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
        # The load may ride an interstate assignment (``f = F[x]``) instead of a copy into a scalar array.
        values = self.assignments.get(scalar, [])
        loaded = [load(value) for value in values]
        if values and all(item is not None and item[1] in members and item[0] == loaded[0][0] for item in loaded):
            return loaded[0][0]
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
    """``(proof, declared pointers)`` when ``loop`` is top-level and segment-confined; ``None`` otherwise."""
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
    """Lift the clone proven; pin the fallback sequential."""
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


#: The evidence a cut loop carries: the premise and where it comes from.
CUT_HINT = (
    "loop bound from a zero tail: every iteration adds a multiple of {weight}, and {array} is zero from its first "
    "zero on ({provenance}), so the iterations from the first zero are no-ops; found once by binary search"
)

#: The first index of ``__a[0:__n]`` holding zero (``__n`` when none does): the zeros are a suffix.
SEARCH = """
__l = 0
__h = __n
while __l < __h:
    __m = (__l + __h) // 2
    if __a[__m] == 0:
        __h = __m
    else:
        __l = __m + 1
__k = __l
"""

#: Calls whose result is zero when their one argument is.
ZERO_PRESERVING = {"conj", "real", "imag", "abs", "complex128", "complex64", "float64", "float32"}
#: Library nodes that are zero when one input is (bilinear) or when their one input is (linear).
BILINEAR = (MatMul,)
LINEAR = (FFT, IFFT, TensorTranspose, Transpose)


class Value(NamedTuple):
    """What is known of a value when the weight is zero: ``zero``; ``same`` as element ``point`` of ``array``;
    ``held``, a temporary that holds ``array[point]`` at its element ``at``; or ``other``."""

    kind: str
    array: str = ""
    point: tuple[Any, ...] = ()
    at: tuple[Any, ...] = ()


ZERO = Value("zero")
OTHER = Value("other")


class Weight(NamedTuple):
    """The read ``array[rows..., var + offset]`` of the loop's weight."""

    array: str
    rows: tuple[Any, ...]
    offset: Any


def point_of(subset: subsets.Subset | None) -> tuple[Any, ...] | None:
    """The one element ``subset`` names, else ``None``."""
    if subset is None or any(not symbolic.equal_valued(rng[1] - rng[0], 0) for rng in subset.ndrange()):
        return None
    return tuple(rng[0] for rng in subset.ndrange())


def same_point(first: tuple[Any, ...] | None, second: tuple[Any, ...]) -> bool:
    """Whether the points ``first`` and ``second`` name the same element."""
    return (
        first is not None
        and len(first) == len(second)
        and all(symbolic.equal_valued(a - b, 0) for a, b in zip(first, second))
    )


def expression_value(node: ast.expr, env: dict[str, Value]) -> Value:
    """The :class:`Value` of a tasklet expression over ``env``."""
    if isinstance(node, ast.Constant):
        return ZERO if node.value == 0 else OTHER
    if isinstance(node, ast.Name):
        return env.get(node.id, OTHER)
    if isinstance(node, ast.UnaryOp):
        inner = expression_value(node.operand, env)
        return inner if isinstance(node.op, ast.UAdd) or inner == ZERO else OTHER
    if isinstance(node, ast.BinOp):
        left, right = expression_value(node.left, env), expression_value(node.right, env)
        if isinstance(node.op, ast.Mult):
            return ZERO if ZERO in (left, right) else OTHER
        if isinstance(node.op, ast.Div):
            return ZERO if left == ZERO else OTHER
        if isinstance(node.op, (ast.Add, ast.Sub)):
            if left == ZERO and right == ZERO:
                return ZERO
            # D + 0 and D - 0 are D, and 0 + D is D
            if right == ZERO and left.kind == "same":
                return left
            if left == ZERO and right.kind == "same" and isinstance(node.op, ast.Add):
                return right
        return OTHER
    if isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords:
        func = node.func
        name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
        return ZERO if name in ZERO_PRESERVING and expression_value(node.args[0], env) == ZERO else OTHER
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
        return ZERO if env.get(node.value.id, OTHER) == ZERO else OTHER
    return OTHER


def tasklet_values(code: str, env: dict[str, Value]) -> dict[str, Value]:
    """The :class:`Value` of every name ``code`` assigns, run statement by statement over ``env``; nothing is known of a
    statement that is not a plain assignment."""
    env = dict(env)
    for statement in ast.parse(code).body:
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
            target = statement.targets[0]
            target = target.value if isinstance(target, ast.Subscript) else target
            if isinstance(target, ast.Name):
                env[target.id] = expression_value(statement.value, env)
                continue
        return {}
    return env


def join(values: list[Value]) -> Value:
    """The one :class:`Value` every entry of ``values`` is, else ``other``."""
    return values[0] if values and all(v == values[0] for v in values) and values[0].kind != "other" else OTHER


def bounded(subset: subsets.Subset) -> subsets.Subset:
    """``subset`` with every index of the form ``x mod c`` widened to the whole of ``0 .. c - 1``."""
    ranges = []
    for begin, end, step in subset.ndrange():
        if begin == end and isinstance(begin, sympy.Mod) and begin.args[1].is_Integer and begin.args[1] > 0:
            begin, end = 0, begin.args[1] - 1
        ranges.append((begin, end, step))
    return subsets.Range(ranges)


def is_sum(edge: MultiConnectorEdge) -> bool:
    """Whether the memlet of ``edge`` is a sum WCR."""
    return edge.data.wcr is not None and detect_reduction_type(edge.data.wcr) == dtypes.ReductionType.Sum


class ZeroTailProof:
    """Whether an iteration of ``loop`` with ``weight`` zero leaves every container read after the loop unchanged."""

    def __init__(self, loop: LoopRegion, weight: Weight) -> None:
        self.loop, self.weight, self.sdfg = loop, weight, loop.sdfg
        self.states = list(loop.states())
        var = symbolic.pystr_to_symbolic(loop.loop_variable)
        self.bound = {
            symbolic.pystr_to_symbolic(k): symbolic.pystr_to_symbolic(v) for k, v in body_assignments(loop).items()
        }
        self.read_point = (*weight.rows, var + weight.offset)
        self.members: dict[str, set[str]] = {}
        self.root: dict[str, str] = {}
        for state in self.states:
            for edge in state.edges():
                if "views" in (edge.src_conn, edge.dst_conn) and isinstance(edge.src, nodes.AccessNode):
                    self.merge(edge.src.data, edge.dst.data)
        written = {
            self.name_root(dn.data) for state in self.states for dn in state.data_nodes() if is_written(state, dn)
        }
        self.written = written
        self.persistent = {
            r
            for r in written
            if not self.sdfg.arrays[r].transient
            or loop_analysis.read_outside(self.sdfg, loop, set(), self.members.get(r, {r}))
        }
        self.values: dict[str, Value] = {}
        self.memo: dict[tuple[int, int], dict[str, Value]] = {}

    def resolve(self, point: tuple[Any, ...]) -> tuple[Any, ...]:
        """``point`` with the symbols the body binds replaced by their values."""
        for depth in range(4):
            point = tuple(sympy.sympify(p).subs(self.bound) for p in point)
        return point

    def point(self, subset: subsets.Subset | None) -> tuple[Any, ...] | None:
        found = point_of(subset)
        return None if found is None else self.resolve(found)

    def merge(self, first: str, second: str) -> None:
        a, b = self.name_root(first), self.name_root(second)
        if a != b:
            self.members.setdefault(a, {a}).update(self.members.pop(b, {b}))
            for name in self.members[a]:
                self.root[name] = a

    def name_root(self, name: str) -> str:
        return self.root.get(name, name)

    def read_value(self, state: SDFGState, path: list[MultiConnectorEdge]) -> Value:
        """The value an access node delivers along ``path``."""
        last = path[-1]
        subset = last.data.get_src_subset(last, state) if isinstance(last.src, nodes.AccessNode) else last.data.subset
        root = self.name_root(path[0].src.data)
        point = self.point(subset)
        if root == self.weight.array and same_point(point, self.read_point):
            return ZERO
        if root in self.persistent:
            return OTHER if point is None else Value("same", root, point)
        return self.values.get(root, ZERO) if root in self.written else OTHER

    def source_value(self, state: SDFGState, edge: MultiConnectorEdge) -> Value:
        """The value delivered along ``edge``, into a node of ``state``."""
        path = state.memlet_path(edge)
        src = path[0].src
        if isinstance(src, nodes.AccessNode):
            return self.read_value(state, path)
        if isinstance(src, (nodes.Tasklet, nodes.LibraryNode)):
            return self.node_values(state, src).get(path[0].src_conn, OTHER)
        return OTHER

    def node_values(self, state: SDFGState, node: nodes.Node) -> dict[str, Value]:
        key = (id(state), id(node))
        if key not in self.memo:
            self.memo[key] = {}
            ins = {e.dst_conn: self.source_value(state, e) for e in state.in_edges(node) if not e.data.is_empty()}
            if isinstance(node, nodes.Tasklet) and node.language == dtypes.Language.Python:
                found = tasklet_values(node.code.as_string, ins)
                self.memo[key] = {c: found.get(c, OTHER) for c in node.out_connectors}
            elif isinstance(node, nodes.LibraryNode):
                zero = (
                    ZERO in ins.values()
                    if isinstance(node, BILINEAR)
                    else bool(ins) and all(v == ZERO for v in ins.values())
                    if isinstance(node, LINEAR)
                    else False
                )
                self.memo[key] = dict.fromkeys(node.out_connectors, ZERO if zero else OTHER)
        return self.memo[key]

    def stores(self):
        """``(state, node, path, value)`` of every store into a container of the loop."""
        for state in self.states:
            for dn in state.data_nodes():
                for edge in state.in_edges(dn):
                    if edge.data.is_empty() or "views" in (edge.src_conn, edge.dst_conn):
                        continue
                    path = state.memlet_path(edge)
                    src = path[0].src
                    if isinstance(src, nodes.AccessNode):
                        value = self.read_value(state, path)
                    else:
                        value = self.node_values(state, src).get(path[0].src_conn, OTHER)
                    yield state, dn, path, value

    def written_subset(self, state: SDFGState, path: list[MultiConnectorEdge]) -> subsets.Subset | None:
        first = path[0]
        return first.data.get_dst_subset(first, state) if isinstance(first.dst, nodes.AccessNode) else first.data.subset

    def stored_value(self, state: SDFGState, path: list[MultiConnectorEdge], value: Value) -> Value:
        """The value a store leaves in a private container."""
        if is_sum(path[0]):
            return ZERO if value == ZERO else OTHER
        if value.kind == "same" and not isinstance(path[0].src, nodes.AccessNode):
            point = self.point(self.written_subset(state, path))
            return OTHER if point is None else Value("held", value.array, value.point, point)
        return value if value == ZERO else OTHER

    def identity(self, state: SDFGState, dn: nodes.AccessNode, path: list[MultiConnectorEdge], value: Value) -> bool:
        """Whether the store leaves its element of the persistent container as it was."""
        root = self.name_root(dn.data)
        if is_sum(path[0]):
            return value == ZERO
        target = self.written_subset(state, path)
        if value.kind == "same" and not isinstance(path[0].src, nodes.AccessNode):
            return value.array == root and same_point(self.point(target), value.point)
        if value.kind == "held" and isinstance(path[0].src, nodes.AccessNode) and value.array == root:
            element = self.copied_element(state, path, value.at)
            return element is not None and same_point(self.resolve(element), value.point)
        return False

    def copied_element(self, state: SDFGState, path: list[MultiConnectorEdge], at: tuple[Any, ...]):
        """Where the copy ``path`` puts the element ``at`` of the temporary it reads, else ``None``: the dimensions
        of both ends that are not one element pair up in order."""
        first = path[0]
        source = first.data.get_src_subset(first, state)
        if source is None:
            source = subsets.Range.from_array(self.sdfg.arrays[first.src.data])
        src, dst = source.ndrange(), self.written_subset(state, path).ndrange()
        free_src = [k for k, (b, e, st) in enumerate(src) if not symbolic.equal_valued(e - b, 0)]
        free_dst = [k for k, (b, e, st) in enumerate(dst) if not symbolic.equal_valued(e - b, 0)]
        pinned = [k for k in range(len(src)) if k not in free_src]
        if len(src) != len(at) or len(free_src) != len(free_dst):
            return None
        if any(not symbolic.equal_valued(at[k] - src[k][0], 0) for k in pinned):
            return None
        element = [rng[0] for rng in dst]
        for sk, dk in zip(free_src, free_dst):
            element[dk] = dst[dk][0] + at[sk] - src[sk][0]
        return tuple(element)

    def settle(self) -> None:
        """Lower :attr:`values` to the greatest fixpoint: every private container's value joins its stores'."""
        for rounds in range(8):
            self.memo.clear()
            found: dict[str, list[Value]] = {}
            for state, dn, path, value in self.stores():
                root = self.name_root(dn.data)
                if root not in self.persistent:
                    found.setdefault(root, []).append(self.stored_value(state, path, value))
            new = {root: join(values) for root, values in found.items()}
            if new == self.values:
                return
            self.values = {r: v if r not in self.values or self.values[r] == v else OTHER for r, v in new.items()}
        self.values = dict.fromkeys(self.values, OTHER)

    def seal(self) -> None:
        """Nothing is known of a private container no store was seen to fill."""
        for root in self.written - self.persistent:
            self.values.setdefault(root, OTHER)

    def accessed(self, root: str, facts: symbolic.Facts):
        """``(state, node, subset, is_store)`` of every read and every full-value store of the container ``root``, in
        the coordinates of ``root``. An access through a view reads all of ``root`` and stores all of it only when
        the view spans ``root`` and the store fills the view."""
        whole = subsets.Range.from_array(self.sdfg.arrays[root])
        for state in self.states:
            for dn in state.data_nodes():
                if self.name_root(dn.data) != root:
                    continue
                full = subsets.Range.from_array(self.sdfg.arrays[dn.data])
                spans = dn.data == root or any(
                    "views" in (e.src_conn, e.dst_conn)
                    and root in (e.src.data, e.dst.data)
                    and e.data.subset is not None
                    and e.data.subset.covers_precise(whole, facts)
                    for e in state.all_edges(dn)
                )
                for edge in state.out_edges(dn):
                    if not edge.data.is_empty() and "views" not in (edge.src_conn, edge.dst_conn):
                        read = edge.data.get_src_subset(edge, state) or full
                        yield state, dn, bounded(read) if dn.data == root else whole, False
                for edge in state.in_edges(dn):
                    if not edge.data.is_empty() and "views" not in (edge.src_conn, edge.dst_conn):
                        if edge.data.wcr is None and not edge.data.dynamic:
                            stored = edge.data.get_dst_subset(edge, state) or full
                            if dn.data == root:
                                yield state, dn, stored, True
                            elif spans and stored.covers_precise(full, facts):
                                yield state, dn, whole, True

    def ancestry(self, state: SDFGState) -> list[Any]:
        """``state`` and every block that contains it, up to the loop."""
        chain: list[Any] = [state]
        while chain[-1] is not self.loop:
            chain.append(chain[-1].parent_graph)
        return chain

    def dominates(self, write: SDFGState, read: SDFGState, write_node, read_node) -> bool:
        """Whether ``write`` runs before ``read`` on every path through an iteration."""
        chain = self.ancestry(read)
        region = write.parent_graph
        if not any(block is region for block in chain):
            return False
        block = chain[[b is region for b in chain].index(True) - 1]
        if block is write:
            return nx.has_path(write.nx, write_node, read_node)
        idom = nx.immediate_dominators(region.nx, region.start_block)
        while block is not region.start_block:
            block = idom[block]
            if block is write:
                return True
        return write is region.start_block

    def covered(self, root: str) -> bool:
        """Whether every element of the container ``root`` that the loop reads was stored earlier in the same
        iteration, by stores that run on every path to the read."""
        facts = SymbolResolver().facts_at(self.loop)
        events = list(self.accessed(root, facts))
        stores = [e for e in events if e[3]]
        for state, dn, subset, is_store in events:
            if is_store:
                continue
            if not any(
                self.dominates(ws, state, wn, dn) and w_subset.covers_precise(subset, facts)
                for ws, wn, w_subset, w_store in stores
            ):
                return False
        return True

    def holds(self) -> bool:
        if any(len(self.members.get(r, {r})) > 1 for r in self.persistent):
            return False
        self.settle()
        self.seal()
        if any(v.kind != "other" and not self.covered(r) for r, v in self.values.items()):
            return False
        self.memo.clear()
        return all(
            self.identity(state, dn, path, value)
            for state, dn, path, value in self.stores()
            if self.name_root(dn.data) in self.persistent
        )


def weight_candidates(loop: LoopRegion) -> list[Weight]:
    """The reads ``A[rows..., var + c]`` of an array the loop does not write, with ``rows`` and ``c`` invariant."""
    sdfg = loop.sdfg
    var = symbolic.pystr_to_symbolic(loop.loop_variable)
    written = loop_analysis.written_names(loop)
    mapping = {symbolic.pystr_to_symbolic(k): symbolic.pystr_to_symbolic(v) for k, v in body_assignments(loop).items()}
    invariant = set(sdfg.symbols) - written - {loop.loop_variable}
    found: dict[tuple[str, str], Weight] = {}
    for state in loop.states():
        for dn in state.data_nodes():
            desc = sdfg.arrays[dn.data]
            if dn.data in written or desc.transient or not isinstance(desc, data.Array) or not desc.shape:
                continue
            for edge in state.out_edges(dn):
                if edge.data.is_empty():
                    continue
                point = point_of(state.memlet_path(edge)[-1].data.subset)
                if point is None:
                    continue
                point = tuple(sympy.sympify(p).subs(mapping) for p in point)
                offset = sympy.simplify(point[-1] - var)
                names = {str(s) for p in (*point[:-1], offset) for s in p.free_symbols}
                if names <= invariant:
                    found.setdefault((dn.data, str(point)), Weight(dn.data, tuple(point[:-1]), offset))
    return list(found.values())


def heavy(loop: LoopRegion) -> bool:
    """Whether ``loop``'s body holds a loop, map or library node, and nothing that jumps or nests an SDFG."""
    blocks = list(loop.all_control_flow_blocks())
    if any(isinstance(b, (BreakBlock, ContinueBlock, ReturnBlock)) for b in blocks):
        return False
    held = [n for b in blocks if isinstance(b, SDFGState) for n in b.nodes()]
    if any(isinstance(n, nodes.NestedSDFG) for n in held):
        return False
    return any(isinstance(b, LoopRegion) for b in blocks) or any(
        isinstance(n, (nodes.MapEntry, nodes.LibraryNode)) for n in held
    )


def zero_weighted(loop: LoopRegion, unread_after: bool = True) -> Weight | None:
    """The :class:`Weight` whose zero turns every iteration of ``loop`` into a no-op, else ``None``. With
    ``unread_after`` off the symbols the body binds may be read elsewhere: the fallback copy of a versioned loop reads
    them too, but only one of the two runs."""
    sdfg = loop.sdfg
    var = loop.loop_variable
    if not var or loop_analysis.get_loop_stride(loop) != 1 or not heavy(loop):
        return None
    if loop_analysis.get_init_assignment(loop) is None or loop_analysis.get_loop_end(loop) is None:
        return None
    # Skipped iterations no longer bind the symbols the body assigns, nor leave the loop variable at its exit value
    symbols = {name for edge in loop.all_interstate_edges() for name in edge.data.assignments} | {var}
    if unread_after and loop_analysis.read_outside(sdfg, loop, symbols, set()):
        return None
    for weight in weight_candidates(loop):
        if ZeroTailProof(loop, weight).holds():
            return weight
    return None


def premise(loop: LoopRegion, weight: Weight) -> bool:
    """Whether a ``ZERO_TAIL`` fact on entry to ``loop`` covers the last axis of the weight array."""
    shape = loop.sdfg.arrays[weight.array].shape
    return any(
        fact.kind is symbolic.PremiseKind.ZERO_TAIL
        and fact.lo is not None
        and fact.hi is not None
        and symbolic.equal_valued(fact.lo, 0)
        and symbolic.equal_valued(fact.hi, shape[-1] - 1)
        for fact in array_facts.facts_at(loop.sdfg, loop, [weight.array])
    )


def cut_loop(loop: LoopRegion, weight: Weight, provenance: str) -> None:
    """Search the first zero of the weight before ``loop`` and stop ``loop`` there."""
    sdfg = loop.sdfg
    region: ControlFlowRegion = loop.parent_graph
    var = loop.loop_variable
    low = symbolic.symstr(loop_analysis.get_init_assignment(loop))
    high = symbolic.symstr(loop_analysis.get_loop_end(loop) + 1)
    shift = symbolic.symstr(weight.offset)
    rows = "".join(f"{symbolic.symstr(r)}, " for r in weight.rows)
    found = sdfg.add_array(f"{weight.array}_tail", [1], dtypes.int64, transient=True, find_new_name=True)[0]
    tail = sdfg.find_new_symbol(f"{var}_tail")
    sdfg.add_symbol(tail, dtypes.int64)
    search = region.add_state_before(
        loop,
        f"{weight.array}_tail_search",
        is_start_block=region.start_block is loop,
        assignments={tail: f"{low} + {found}[0]"},
    )
    tasklet = search.add_tasklet(
        f"{weight.array}_tail_search", {"__a": None}, {"__k": dtypes.int64}, f"__n = {high} - ({low})\n{SEARCH}"
    )
    window = Memlet(f"{weight.array}[{rows}({low}) + ({shift}):({high}) + ({shift})]")
    search.add_edge(search.add_read(weight.array), None, tasklet, "__a", window)
    search.add_edge(tasklet, "__k", search.add_write(found), None, Memlet(f"{found}[0]"))
    loop.loop_condition = CodeBlock(f"{var} < {tail}")
    loop.specialization_hint = CUT_HINT.format(
        weight=f"{weight.array}[{rows}{var} + ({shift})]", array=weight.array, provenance=provenance
    )


def zero_tail_check(sdfg: SDFG, before: LoopRegion, array: str, rows: str, extent: str) -> str:
    """Count, in one parallel pass right before ``before``, the positions ``c`` of the last axis of ``array`` (row
    ``rows``) where a zero is followed by a nonzero; returns the new symbol holding the count."""
    count = sdfg.find_new_symbol(f"{array}_tail_breaks")
    sdfg.add_symbol(count, dtypes.int64)
    total = sdfg.add_array(f"{count}_total", [1], dtypes.int64, transient=True, find_new_name=True)[0]
    region = before.parent_graph
    scan = region.add_state_before(
        before, f"{count}_check", is_start_block=region.start_block is before, assignments={count: f"{total}[0]"}
    )
    zero = region.add_state_before(scan, f"{count}_zero", is_start_block=region.start_block is scan)
    init = zero.add_tasklet(f"{count}_zero", {}, {"__out": None}, "__out = 0")
    zero.add_edge(init, "__out", zero.add_write(total), None, Memlet(f"{total}[0]"))
    index = f"{count}_c"
    entry, exit_ = scan.add_map(f"{count}_scan", {index: f"0:({extent}) - 1"})
    entry.specialization_hint = (
        f"runtime check: one pass over {array}[{rows}0:{extent}] (O(n)) counts the positions where a zero is followed "
        f"by a nonzero into {count}; the loops after it branch on {count}"
    )
    step = scan.add_tasklet(
        f"{count}_step", {"__lo": None, "__hi": None}, {"__out": None}, "__out = 1 if (__lo == 0 and __hi != 0) else 0"
    )
    source = scan.add_read(array)
    scan.add_memlet_path(source, entry, step, dst_conn="__lo", memlet=Memlet(f"{array}[{rows}{index}]"))
    scan.add_memlet_path(source, entry, step, dst_conn="__hi", memlet=Memlet(f"{array}[{rows}{index} + 1]"))
    scan.add_memlet_path(
        step, exit_, scan.add_write(total), src_conn="__out", memlet=Memlet(f"{total}[0]", wcr="lambda a, b: a + b")
    )
    return count


def tail_case(loop: LoopRegion) -> Weight | None:
    """The weight whose declared zero tail cuts ``loop``, else ``None``: a ``ZERO_TAIL`` fact must be declared on
    the loop's SDFG or an enclosing one first, so the per-loop proof runs only where a tail could hold."""
    owner: SDFG | None = loop.sdfg
    while owner is not None:
        if any(fact.kind is FactKind.ZERO_TAIL for name in owner.arrays for fact in owner.symbol_repo.data_facts(name)):
            break
        owner = owner.parent_sdfg
    else:
        return None
    weight = zero_weighted(loop)
    if weight is None or not premise(loop, weight):
        return None
    return weight


@explicit_cf_compatible
def tail_hypothesis(loop: LoopRegion, sdfg: SDFG) -> list[Fact] | None:
    """``[]`` when a declared zero tail cuts ``loop`` (the hoisted count check justifies the cut alone), ``None``
    otherwise."""
    del sdfg
    return [] if tail_case(loop) is not None else None


@explicit_cf_compatible
def tail_check(loop: LoopRegion, sdfg: SDFG) -> str | None:
    """The hoisted count of zero-then-nonzero positions of the weight's tail row, as the condition under which the
    cut holds; ``None`` when no declared tail cuts ``loop``."""
    weight = tail_case(loop)
    if weight is None:
        return None
    rows = "".join(f"{symbolic.symstr(r)}, " for r in weight.rows)
    extent = symbolic.symstr(sdfg.arrays[weight.array].shape[-1])
    names = symbolic.free_symbol_names([*weight.rows, sdfg.arrays[weight.array].shape[-1]])
    host = pointer_check_host(loop, weight.array, names)
    return f"{zero_tail_check(sdfg, host, weight.array, rows, extent)} == 0"


@explicit_cf_compatible
def tail_rewrite(par_loop: LoopRegion, owner: SDFG) -> bool:
    """Cut the true-branch clone at the first zero of its weight; return whether it cut."""
    del owner
    found = zero_weighted(par_loop, unread_after=False)
    if found is None:
        raise ValueError(f"{par_loop.label}: the copy lost its zero weight")
    cut_loop(par_loop, found, "declared, checked on entry")
    return True


def tail_declared(loop: LoopRegion) -> bool:
    """Cut ``loop`` in place on its declared zero tail, without a check; return whether it cut."""
    weight = tail_case(loop)
    if weight is None:
        return False
    cut_loop(loop, weight, "declared")
    return True


#: Loops whose iterations add a multiple of a weight ending in zeros version on the hoisted tail count; with
#: checks off the declared tail cuts in place. The true arm stops at the first zero, found by binary search.
ZERO_TAIL_ROW = Contract(
    name="zero_tail",
    fact=FactKind.ZERO_TAIL,
    hypothesis=tail_hypothesis,
    check=tail_check,
    rewrite=tail_rewrite,
)


#: What a lifted row loop is, for a CPF reader: the premise and where it comes from.
#: What a lifted row loop is, for a CPF reader: the premise and where it comes from.
LEVEL_HINT = (
    "parallel -- level-scheduled: the rows {order}[{var}] of one level of {levels} depend only on rows of earlier "
    "levels in the CSR pattern ({indptr}, {indices}), so {target} is written once per row and read only at rows "
    "already final; schedule {provenance}"
)


class Schedule(NamedTuple):
    """The arrays of one level-scheduled row loop."""

    levels: str  # P: level l holds the rows order[levels[l] .. levels[l + 1]]
    order: str  # Q: the rows, level by level
    indptr: str  # R: the CSR row pointers of the dependence pattern
    indices: str  # J: its column indices
    target: str  # W: written at the row, read at the row's columns


def subscript(expr: Any) -> tuple[str, Any] | None:
    """``(A, index)`` when ``expr`` is the one-dimensional load ``A[index]``."""
    if isinstance(expr, symbolic.Subscript) and len(expr.args) == 2:
        return str(expr.args[0]), expr.args[1]
    return None


def resolve(expr: Any, layers: list[dict[str, Any]]) -> Any | None:
    """``expr`` with the bindings of each layer, innermost first, substituted to a fixpoint."""
    for bindings in layers:
        expr = array_facts.bound_expression(expr, bindings, Counter(dict.fromkeys(bindings, 1)))
        if expr is None:
            return None
    return expr


class LevelLoop:
    """The analysis of one candidate row loop; :meth:`prove` returns the :class:`Schedule` or ``None``."""

    def __init__(self, loop: LoopRegion):
        self.loop = loop
        self.var = loop.loop_variable
        self.bindings, assigned = array_facts.loop_bindings(loop)
        # A name assigned twice has no one value: leave it out, so expressions naming it do not resolve
        self.bindings = {k: v for k, v in self.bindings.items() if assigned[k] == 1}

    def segment(self) -> tuple[str, str] | None:
        """``(P, Q)`` when the loop runs over ``[P[e], P[e + 1])`` with unit step and binds a row ``Q[var]``."""
        bounds = array_facts.resolved_range(self.loop)
        if bounds is None or bounds[2] != 1:
            return None
        low, high = subscript(bounds[0]), subscript(bounds[1] + 1)
        if low is None or high is None or low[0] != high[0] or not same(high[1], low[1] + 1):
            return None
        if self.var in {str(s) for s in low[1].free_symbols}:
            return None
        orders = [
            loaded[0]
            for value in self.bindings.values()
            if (loaded := subscript(value)) is not None and same(loaded[1], symbolic.symbol(self.var))
        ]
        return (low[0], orders[0]) if len(orders) == 1 else None

    def iterators(self, state: SDFGState, entry: nodes.MapEntry | None) -> dict[str, tuple[Any, Any]]:
        """Every inner loop's and the map's iterator around an access, with its inclusive range in the loop's names."""
        found: dict[str, tuple[Any, Any]] = {}
        region = state.parent_graph
        while region is not None and region is not self.loop:
            if isinstance(region, LoopRegion) and loop_analysis.get_loop_stride(region) == 1:
                start, end = loop_analysis.get_init_assignment(region), loop_analysis.get_loop_end(region)
                if start is not None and end is not None:
                    found[region.loop_variable] = (start, end)
            region = region.parent_graph
        if entry is not None:
            for param, (begin, end, step) in zip(entry.map.params, entry.map.range):
                if step == 1:
                    found[param] = (begin, end)
        return found

    def classify(self, index: Any, iterators: dict[str, tuple[Any, Any]], order: str) -> tuple[str, str] | str | None:
        """``"own"`` for ``Q[var]``, ``(R, J)`` for a column read, else ``None``."""
        row = symbolic.pystr_to_symbolic(f"{order}[{self.var}]")
        if same(index, row):
            return "own"
        loaded = subscript(index)
        if loaded is None or not isinstance(loaded[1], sympy.Symbol) or str(loaded[1]) not in iterators:
            return None
        begin, end = (resolve(b, [self.bindings]) for b in iterators[str(loaded[1])])
        first, last = subscript(begin), subscript(None if end is None else end + 1)
        if first is None or last is None or first[0] != last[0]:
            return None
        if not same(first[1], row) or not same(last[1], row + 1):
            return None
        return (first[0], loaded[0])

    def accesses(self, target: str, order: str) -> OrderedSet | None:
        """The CSR patterns ``(R, J)`` of ``target``'s reads, when its writes are at its row, reads at row/columns."""
        arrays = self.loop.sdfg.arrays
        if any(m.data == target for e in self.loop.all_interstate_edges() for m in e.data.get_read_memlets(arrays)):
            return None
        patterns: OrderedSet = OrderedSet()
        states = [b for b in self.loop.all_control_flow_blocks() if isinstance(b, SDFGState)]
        for block in [self.loop, *self.loop.all_control_flow_blocks()]:
            if not isinstance(block, SDFGState) and any(m.data == target for m in block.get_meta_read_memlets()):
                return None
        for state in states:
            for node in state.data_nodes():
                if node.data != target:
                    continue
                for edge in state.in_edges(node):
                    if edge.data.is_empty():
                        continue
                    subset = edge.data.get_dst_subset(edge, state)
                    if isinstance(edge.src, (nodes.MapExit, nodes.NestedSDFG)) or subset is None or len(subset) != 1:
                        return None
                    index = resolve(subset[0][0], [self.bindings])
                    if subset.num_elements() != 1 or index is None or self.classify(index, {}, order) != "own":
                        return None
                for edge in state.out_edges(node):
                    if edge.data.is_empty():
                        continue
                    found = self.reads(state, edge, order)
                    if found is None:
                        return None
                    patterns |= found
        return patterns

    def reads(self, state: SDFGState, edge: Any, order: str) -> OrderedSet | None:
        """The patterns of the reads behind ``edge``: a direct read, or one map scope over one nested SDFG."""
        from dace.transformation.interstate.loop_to_map import nested_bindings  # avoid an import loop

        if not isinstance(edge.dst, (nodes.MapEntry, nodes.NestedSDFG)):
            return self.read_at(edge.data.get_src_subset(edge, state), self.iterators(state, None), [], order)
        if not isinstance(edge.dst, nodes.MapEntry) or not edge.dst_conn or not edge.dst_conn.startswith("IN_"):
            return None
        entry = edge.dst
        found: OrderedSet = OrderedSet()
        for inner in state.out_edges_by_connector(entry, "OUT_" + edge.dst_conn[len("IN_") :]):
            nested = inner.dst
            # Indices inside are absolute only when the nested SDFG receives the whole array
            whole = array_facts.covers_whole(inner.data.subset, state.sdfg.arrays[edge.data.data])
            if not isinstance(nested, nodes.NestedSDFG) or inner.data.is_empty() or not whole:
                return None
            layers = [
                nested_bindings(state, nested),
                {
                    name: symbolic.pystr_to_symbolic(str(value))
                    for name, value in nested.symbol_mapping.items()
                    if str(value) != name
                },
            ]
            iterators = self.iterators(state, entry)
            for block in nested.sdfg.all_control_flow_blocks():
                if not isinstance(block, SDFGState):
                    if any(m.data == inner.dst_conn for m in block.get_meta_read_memlets()):
                        return None
                    continue
                for node in block.data_nodes():
                    if node.data != inner.dst_conn:
                        continue
                    if any(not e.data.is_empty() for e in block.in_edges(node)):
                        return None
                    for read in block.out_edges(node):
                        if read.data.is_empty():
                            continue
                        if isinstance(read.dst, (nodes.MapEntry, nodes.NestedSDFG)):
                            return None
                        patterns = self.read_at(read.data.get_src_subset(read, block), iterators, layers, order)
                        if patterns is None:
                            return None
                        found |= patterns
        return found

    def read_at(
        self, subset: Any, iterators: dict[str, tuple[Any, Any]], layers: list[dict[str, Any]], order: str
    ) -> OrderedSet | None:
        if subset is None or len(subset) != 1 or subset.num_elements() != 1:
            return None
        index = resolve(subset[0][0], [*layers, self.bindings])
        kind = None if index is None else self.classify(index, iterators, order)
        if kind is None:
            return None
        return OrderedSet() if kind == "own" else OrderedSet([kind])

    def prove(self, target: str) -> Schedule | None:
        found = self.segment()
        if found is None:
            return None
        levels, order = found
        patterns = self.accesses(target, order)
        if patterns is None or len(patterns) != 1:
            return None
        indptr, indices = next(iter(patterns))
        named = (levels, order, indptr, indices)
        sdfg = self.loop.sdfg
        if target in named or any(n not in sdfg.arrays or len(sdfg.arrays[n].shape) != 1 for n in named):
            return None
        return Schedule(levels, order, indptr, indices, target)


def level_declared(loop: LoopRegion, schedule: Schedule) -> bool:
    """Whether the program declares ``schedule`` valid: ``order``/``levels`` and ``indices``/``indptr`` carry the
    program's only two ``LEVEL_SCHEDULE`` facts."""
    resolver = SymbolResolver()
    kind = symbolic.PremiseKind.LEVEL_SCHEDULE
    order = [f.segments for f in resolver.data_facts_at(loop, schedule.order) if f.kind is kind]
    indices = [f.segments for f in resolver.data_facts_at(loop, schedule.indices) if f.kind is kind]
    sdfg = loop.sdfg
    every = [f for name in sdfg.arrays for f in sdfg.data_assumptions(name) if f.kind is kind]
    return order == [schedule.levels] and indices == [schedule.indptr] and len(every) == 2


def anchor_of(loop: LoopRegion, schedule: Schedule) -> ControlFlowBlock:
    """The outermost block around ``loop`` writing none of the schedule's arrays; the guard runs before it."""
    names = (schedule.levels, schedule.order, schedule.indptr, schedule.indices)
    anchor: ControlFlowBlock = loop
    region = loop.parent_graph
    while isinstance(region, LoopRegion) and not any(array_facts.writes(region, n) for n in names):
        anchor, region = region, region.parent_graph
    return anchor


#: The fewest rows a nonempty level must hold, on average, for the row doall to pay its barrier (CPU) or launch (GPU).
#: Measured on GH200: a CPU barrier of 72 threads costs ~12.6 us and a row ~25 ns sequentially, breaking even near 500
#: rows a level; a GPU launch ~3.6 us against ~30 ns a row, near 120. At 85 rows a level (thermal1) the doall lost on
#: both (0.13x CPU, 0.59x GPU), at 991 (thermal2) it won (1.05x CPU, 5.1x GPU).
ROWS_PER_LEVEL = 512


def add_level_check(
    sdfg: SDFG, anchor: ControlFlowBlock, schedule: Schedule, validity: bool
) -> tuple[str, list[LoopRegion]]:
    """Splice before ``anchor`` the checks the row doall runs under; return the condition and check loops.
    First the O(levels) cut-off (rows average at least :data:`ROWS_PER_LEVEL` a nonempty level); with
    ``validity``, only when it holds, the O(nnz) validity check. A failed check runs the sequential arm."""
    levels, order, indptr, indices = schedule.levels, schedule.order, schedule.indptr, schedule.indices
    rows = symbolic.simplify(sdfg.arrays[indptr].shape[0] - 1)
    count = symbolic.simplify(sdfg.arrays[levels].shape[0] - 1)
    taken: OrderedSet = OrderedSet()

    def fresh(base: str) -> str:
        name, index = sdfg.find_new_symbol(base), 0
        while name in taken:
            name, index = sdfg.find_new_symbol(f"{base}_{index}"), index + 1
        taken.add(name)
        return name

    def array(size: Any) -> str:
        return sdfg.add_transient(sdfg.temp_data_name(), (size,), dtypes.int64, find_new_name=True)[0]

    def counted(parent: ControlFlowRegion, label: str, var: str, first: str, end: str) -> LoopRegion:
        loop = LoopRegion(label, f"{var} < {end}", var, f"{var} = {first}", f"{var} = {var} + 1")
        parent.add_node(loop, is_start_block=parent.number_of_nodes() == 0)
        return loop

    def compute(
        state: SDFGState,
        label: str,
        code: str,
        reads: dict[str, str],
        writes: dict[str, str],
        sums: tuple = (),
        dynamic: bool = False,
    ) -> None:
        """A tasklet ``code`` reading/writing one element each; ``sums`` connectors add (reduction), ``dynamic``
        ones only when written."""
        tasklet = state.add_tasklet(label, dict.fromkeys(reads), dict.fromkeys(writes), code)
        for connector, element in reads.items():
            state.add_edge(state.add_read(element.split("[", 1)[0]), None, tasklet, connector, Memlet(element))
        for connector, element in writes.items():
            memlet = Memlet(element, wcr="lambda a, b: a + b" if connector in sums else None, dynamic=dynamic)
            state.add_edge(tasklet, connector, state.add_write(element.split("[", 1)[0]), None, memlet)

    def count_if(state: SDFGState, label: str, total: str, condition: str, reads: dict[str, str]) -> None:
        # Adds only on a hit: an atomic add of 0 per nonzero, all into one element, cost most of the check
        code = f"if {condition}:\n    __add = 1"
        compute(state, label, code, reads, {"__add": f"{total}[0]"}, ("__add",), dynamic=True)

    def bound_loop(
        parent: ControlFlowRegion, label: str, var: str, pointer: str, segment: str
    ) -> tuple[SDFGState, LoopRegion]:
        """``for var in [pointer[segment], pointer[segment + 1])``, bounds bound on the entry edge."""
        first, last = fresh("__lvl_first"), fresh("__lvl_last")
        bind = parent.add_state(f"{label}_bind", is_start_block=parent.number_of_nodes() == 0)
        loop = LoopRegion(label, f"{var} < {last}", var, f"{var} = {first}", f"{var} = {var} + 1")
        parent.add_node(loop)
        assignments = {first: f"{pointer}[{segment}]", last: f"{pointer}[{segment} + 1]"}
        parent.add_edge(bind, loop, InterstateEdge(assignments=assignments))
        return bind, loop

    check = ControlFlowRegion("level_schedule_check", sdfg=sdfg)
    nonempty, bad = array(1), array(1)
    start = check.add_state("lvl_check_start", is_start_block=True)
    compute(start, "lvl_zero", "__a = 0\n__b = 0", {}, {"__a": f"{nonempty}[0]", "__b": f"{bad}[0]"})
    # The cut-off: how many levels hold a row
    lv = fresh("__lvl_l")
    occupied = counted(check, "lvl_check_occupied", lv, "0", str(count))
    count_if(
        occupied.add_state("occupied", is_start_block=True),
        "lvl_occupied",
        nonempty,
        "__hi > __lo",
        {"__lo": f"{levels}[{lv}]", "__hi": f"{levels}[{lv} + 1]"},
    )
    found = {fresh("__lvl_nonempty"): f"{nonempty}[0]"}
    scheduled = fresh("__lvl_rows")
    found[scheduled] = f"{levels}[{count}] - {levels}[0]"
    cutoff = f"{scheduled} >= {ROWS_PER_LEVEL} * {list(found)[0]}"
    positions: dict[str, str] = {}
    if validity:
        validate = ControlFlowRegion("lvl_check_valid_body", sdfg=sdfg)
        # The O(nnz) check runs only when the O(levels) cut-off admits the doall
        branch = ConditionalBlock("lvl_check_valid", sdfg=sdfg, parent=check)
        branch.add_branch(cutoff, validate)
        check.add_node(branch)
        check.add_edge(occupied, branch, InterstateEdge(assignments=dict(found)))
        level, owner = array(rows), array(rows)
        # A level pointer that falls lets two levels claim one position
        monotone = occupied.start_block
        count_if(monotone, "lvl_falls", bad, "__hi < __lo", {"__lo": f"{levels}[{lv}]", "__hi": f"{levels}[{lv} + 1]"})
        # Every row starts in no level
        i = fresh("__lvl_i")
        clear = counted(validate, "lvl_check_clear", i, "0", str(rows))
        compute(
            clear.add_state("clear", is_start_block=True), "lvl_clear", "__out = -1", {}, {"__out": f"{level}[{i}]"}
        )
        # Each position learns its level: contiguous stores, no atomics
        lv, t = fresh("__lvl_l"), fresh("__lvl_t")
        spread = counted(validate, "lvl_check_spread", lv, "0", str(count))
        members = bound_loop(spread, "lvl_check_members", t, levels, lv)[1]
        compute(
            members.add_state("spread", is_start_block=True),
            "lvl_spread",
            f"__out = {lv}",
            {},
            {"__out": f"{owner}[{t}]"},
        )
        # Each scheduled row gets the level of its position, over the positions so the work balances
        first, last, t, row = fresh("__lvl_p0"), fresh("__lvl_p1"), fresh("__lvl_t"), fresh("__lvl_row")
        assign = counted(validate, "lvl_check_assign", t, first, last)
        bind = assign.add_state("bind", is_start_block=True)
        mark = assign.add_state("mark")
        assign.add_edge(bind, mark, InterstateEdge(assignments={row: f"{order}[{t}]"}))
        compute(mark, "lvl_mark", "__out = __lv", {"__lv": f"{owner}[{t}]"}, {"__out": f"{level}[{row}]"})
        # A row in two levels keeps one of them, so the other position disagrees. A row twice in one level is
        # computed twice from the same earlier levels, the same value as the sequential sweep.
        t, r, k, col = fresh("__lvl_t"), fresh("__lvl_r"), fresh("__lvl_k"), fresh("__lvl_col")
        depend = counted(validate, "lvl_check_depend", t, first, last)
        bind = depend.add_state("bind", is_start_block=True)
        once = depend.add_state("once")
        depend.add_edge(bind, once, InterstateEdge(assignments={r: f"{order}[{t}]"}))
        count_if(once, "lvl_once", bad, "__got != __own", {"__got": f"{level}[{r}]", "__own": f"{owner}[{t}]"})
        entry, nonzeros = bound_loop(depend, "lvl_check_nonzeros", k, indptr, r)
        depend.add_edge(once, entry, InterstateEdge())
        bind = nonzeros.add_state("bind", is_start_block=True)
        earlier = nonzeros.add_state("earlier")
        nonzeros.add_edge(bind, earlier, InterstateEdge(assignments={col: f"{indices}[{k}]"}))
        # Every dependence of a scheduled row lies in an earlier level (an unscheduled one, -1, too)
        count_if(
            earlier,
            "lvl_earlier",
            bad,
            f"{col} != {r} and __dep >= __own",
            {"__own": f"{owner}[{t}]", "__dep": f"{level}[{col}]"},
        )
        validate.add_edge(clear, spread, InterstateEdge())
        positions = {first: f"{levels}[0]", last: f"{levels}[{count}]"}
        validate.add_edge(spread, assign, InterstateEdge(assignments=positions))
        validate.add_edge(assign, depend, InterstateEdge())
    check.add_edge(start, occupied, InterstateEdge())

    parent = anchor.parent_graph
    was_start = parent.start_block is anchor
    incoming = list(parent.in_edges(anchor))
    parent.add_node(check, is_start_block=was_start)
    for edge in incoming:
        parent.add_edge(edge.src, check, edge.data)
        parent.remove_edge(edge)
    nbad = fresh("__lvl_bad")
    after = {nbad: f"{bad}[0]"} if validity else found
    for name in {**found, **after, **positions}:
        sdfg.add_symbol(name, dtypes.int64)
    parent.add_edge(check, anchor, InterstateEdge(assignments=after))
    loops = [occupied, *([clear, spread, assign, depend] if validity else [])]
    return (f"{cutoff} and {nbad} == 0" if validity else cutoff), loops


#: The check loops whose stores race only on a schedule the check rejects
PROVEN_CHECKS = ("lvl_check_spread", "lvl_check_assign")


def lift_checks(occupied: LoopRegion, *validity: LoopRegion) -> None:
    """Make the check loops doalls (a GPU kernel each). The position/level stores race only on schedules the
    counts flag, so the doall never runs."""
    from dace.transformation.passes.parallelization.parallelize_loops import parallelize_loop

    sdfg = occupied.sdfg
    for loop in (occupied, *validity):
        parallelize_loop(sdfg, loop, proven=loop.label in PROVEN_CHECKS, propagate=False)


def skip_when_empty(loop: LoopRegion) -> None:
    """Run ``loop`` only when its range is not empty (an empty level's doall still costs its barrier)."""
    start, end = loop_analysis.get_init_assignment(loop), loop_analysis.get_loop_end(loop)
    parent = loop.parent_graph
    branch = ConditionalBlock(f"{loop.label}_nonempty", sdfg=loop.sdfg, parent=parent)
    body = ControlFlowRegion(f"{loop.label}_nonempty_body", sdfg=loop.sdfg)
    branch.add_branch(f"({start}) <= ({end})", body)
    was_start = parent.start_block is loop
    incoming, outgoing = list(parent.in_edges(loop)), list(parent.out_edges(loop))
    parent.add_node(branch, is_start_block=was_start)
    for edge in incoming:
        parent.add_edge(edge.src, branch, edge.data)
    for edge in outgoing:
        parent.add_edge(branch, edge.dst, edge.data)
    parent.remove_node(loop)
    body.add_node(loop, is_start_block=True)


def level_case(loop: LoopRegion) -> tuple[Schedule, bool] | None:
    """``(schedule, validity)`` when ``loop`` is a level-scheduled row loop with its target's conflicts waived;
    ``validity``: the schedule needs its run-time check (a declared fact stands for it; guards off refuses it)."""
    # avoid an import cycle
    from dace.transformation.passes.parallelization.parallelize_loops import loop_parallelizes

    if loop.sdfg.parent_sdfg is not None:  # the top-level SDFG only
        return None
    analysis = LevelLoop(loop)
    if analysis.segment() is None:
        return None
    probe = LoopToMap()
    if loop_parallelizes(loop, probe) or probe.last_refusal is None:
        return None
    target = probe.last_refusal.container
    schedule = analysis.prove(target) if target else None
    if schedule is None:
        return None
    probe = LoopToMap()
    probe.contract_arrays = probe.contract_reads = frozenset({target})
    if not loop_parallelizes(loop, probe):
        return None
    validity = not level_declared(loop, schedule)
    if validity and not Config.get_bool("optimizer", "canonicalization", "guards"):
        return None
    return schedule, validity


def level_candidate(block: LoopRegion) -> tuple[LoopRegion, Schedule, bool] | None:
    """``(row, schedule, validity)`` when ``block`` anchors a level-scheduled row loop inside it, else ``None``
    (a row clone under the conditional cannot resolve its bindings)."""
    for region in block.all_control_flow_regions():
        if not isinstance(region, LoopRegion):
            continue
        cased = level_case(region)
        if cased is None:
            continue
        schedule, validity = cased
        if anchor_of(region, schedule) is block:
            return region, schedule, validity
    return None


def level_hypothesis(block: LoopRegion, sdfg: SDFG) -> list[Fact] | None:
    """``[]`` when ``block`` anchors a level-scheduled row loop, else ``None``."""
    del sdfg
    return [] if level_candidate(block) is not None else None


def level_check(block: LoopRegion, sdfg: SDFG) -> str | None:
    """Build and lift the level check before ``block``; return its condition (cut-off alone if declared)."""
    del sdfg
    found = level_candidate(block)
    if found is None:
        return None
    row, schedule, validity = found
    del row
    condition, loops = add_level_check(block.sdfg, block, schedule, validity)
    lift_checks(*loops)
    return condition


def level_rewrite(par_anchor: LoopRegion, owner: SDFG) -> bool:
    """Lift the row clone in the true-branch anchor clone as a doall, hint its maps, pin the fallback clone."""
    # avoid an import cycle
    from dace.transformation.passes.parallelization.parallelize_loops import parallelize_loop

    # The framework pins nothing, so pin the anchor clone in the sibling arm.
    conditional = par_anchor.parent_graph.parent_graph
    if isinstance(conditional, ConditionalBlock) and len(conditional.branches) == 2:
        fallback = conditional.branches[1][1].nodes()[0]
        if isinstance(fallback, LoopRegion):
            fallback.pinned_sequential = True
            fallback.pinned_by = "a run-time loop specialization: it is the in-order arm for inputs its check rejects"
    found = level_candidate(par_anchor)
    if found is None:
        return False
    par_row, schedule, validity = found
    var = par_row.loop_variable
    provenance = "checked once before the level loop" if validity else "declared"
    hint = LEVEL_HINT.format(var=var, provenance=provenance, **schedule._asdict())
    before = OrderedSet(id(n) for n, parent in owner.all_nodes_recursive() if isinstance(n, nodes.MapEntry))
    skip_when_empty(par_row)
    if not parallelize_loop(owner, par_row, proven=True, propagate=False):
        return False
    for node, parent in owner.all_nodes_recursive():
        if isinstance(node, nodes.MapEntry) and id(node) not in before and var in node.map.params:
            node.specialization_hint = "\n".join(h for h in (hint, node.specialization_hint) if h)
    return True


#: Level-scheduled row loops version on the cut-off and, undeclared, the validity check before their anchor.
LEVEL_SCHEDULE_ROW = Contract(
    name="level_scheduled",
    fact=FactKind.LEVEL_SCHEDULE,
    hypothesis=level_hypothesis,
    check=level_check,
    rewrite=level_rewrite,
)


HINT = (
    LoopClass.PARALLEL.prefix + "gather -- {provenance} symmetric adjacency of {tables}: the scatter into {target} "
    "is the owner-computes gather over the same table, each entity summing its neighbours' addends, no atomics"
)


class AdjacencyScatter(NamedTuple):
    """One sum ``target[nbr(k, e), r] += addend[e, r]`` in ``state``, over the slot loop and the entity loops."""

    state: SDFGState
    slot: LoopRegion
    #: The entity loops, outermost first: one per coordinate of an entity.
    entity: list[LoopRegion]
    #: The read and the write of the target element.
    target: list[MultiConnectorEdge[Memlet]]
    addend: MultiConnectorEdge[Memlet]
    #: Per coordinate: the target dimension holding the neighbour's coordinate, the addend dimension holding the
    #: entity's, the symbol the neighbour's coordinate is loaded into, and the table it is loaded from.
    target_dims: list[int]
    addend_dims: list[int]
    symbols: list[str]
    tables: list[str]
    #: The row copies of the tables the neighbours are loaded from (empty when they are loaded from the tables).
    rows: list[str]


def same(a: symbolic.SymbolicType, b: symbolic.SymbolicType) -> bool:
    """Whether the two extents are the same expression."""
    return symbolic.pystr_to_symbolic(f"({a}) - ({b})").expand() == 0


def zero_based(loop: LoopRegion) -> symbolic.SymbolicType | None:
    """The trip count of ``loop`` when it runs its variable from 0 by 1, else None."""
    first, last = loop_analysis.get_init_assignment(loop), loop_analysis.get_loop_end(loop)
    if first is None or last is None or first != 0 or loop_analysis.get_loop_stride(loop) != 1:
        return None
    return last + 1


def points(memlet: Memlet) -> list[str] | None:
    """The index of each dimension of a single-element memlet, else None."""
    if memlet.subset is None or memlet.subset.num_elements() != 1:
        return None
    return [symbolic.symstr(r[0]) for r in memlet.subset.ndrange()]


def row_table(slot: LoopRegion, name: str, extents: list[symbolic.SymbolicType]) -> str | None:
    """The table ``T`` of which ``name`` is the row of the current slot, copied by one state of ``slot``'s own body
    (``name = T[k, ...]``) and written nowhere else, else None."""
    sdfg = slot.sdfg
    writers = [
        (state, node)
        for state in sdfg.states()
        for node in state.data_nodes()
        if node.data == name and state.in_degree(node) > 0
    ]
    if len(writers) != 1 or writers[0][0].parent_graph is not slot:
        return None
    state, node = writers[0]
    edges = state.in_edges(node)
    if len(edges) != 1 or not isinstance(edges[0].src, nodes.AccessNode) or edges[0].data.wcr is not None:
        return None
    copy = edges[0].data
    table = edges[0].src.data
    source = copy.subset if copy.data == table else copy.other_subset
    if source is None:
        return None
    rows = source.ndrange()
    full = [lo == 0 and same(hi + 1, extent) and step == 1 for (lo, hi, step), extent in zip(rows[1:], extents)]
    if len(rows) != len(extents) + 1 or not all(full) or str(rows[0][0]) != slot.loop_variable:
        return None
    return table


def entity_loops(state: SDFGState, count: int) -> tuple[list[LoopRegion], LoopRegion] | None:
    """The ``count`` perfectly nested loops around ``state``, outermost first, and the slot loop around them; the
    innermost runs one empty state, then ``state``."""
    loops = []
    block = state
    for depth in range(count):
        region = block.parent_graph
        if not isinstance(region, LoopRegion) or not region.loop_variable:
            return None
        if loops and region.nodes() != [loops[-1]]:
            return None
        loops.append(region)
        block = region
    inner = loops[0]
    others = [b for b in inner.nodes() if b is not state]
    if len(others) != 1 or not isinstance(others[0], SDFGState) or others[0].nodes():
        return None
    slot = loops[-1].parent_graph
    if not isinstance(slot, LoopRegion) or not slot.loop_variable:
        return None
    return loops[::-1], slot


def adjacency_scatter(state: SDFGState, count: int) -> AdjacencyScatter | None:
    """The :class:`AdjacencyScatter` of ``state`` over ``count`` entity coordinates, else None."""
    found = entity_loops(state, count)
    if found is None:
        return None
    entity, slot = found
    sdfg = state.sdfg
    tasklets = [n for n in state.nodes() if isinstance(n, nodes.Tasklet)]
    if len(tasklets) != 1 or len(state.nodes()) != 4:
        return None
    tasklet = tasklets[0]
    outs = state.out_edges(tasklet)
    if len(outs) != 1 or not isinstance(outs[0].dst, nodes.AccessNode) or outs[0].data.wcr is not None:
        return None
    write = outs[0]
    target = write.dst.data
    desc = sdfg.arrays[target]
    if desc.transient or not isinstance(desc, data.Array) or accumulation(tasklet, state, write.data) != "a sum":
        return None
    reads = [e for e in state.in_edges(tasklet) if e.data.data == target]
    others = [e for e in state.in_edges(tasklet) if e.data.data != target]
    if len(reads) != 1 or len(others) != 1 or str(reads[0].data.subset) != str(write.data.subset):
        return None
    addend = others[0]
    assignments = {}
    for edge in entity[-1].in_edges(state):
        assignments.update(edge.data.assignments)
    variables = [loop.loop_variable for loop in entity]
    extents = [zero_based(loop) for loop in entity]
    degree = zero_based(slot)
    at, of = points(write.data), points(addend.data)
    if at is None or of is None or degree is None or any(e is None for e in extents):
        return None
    symbols = [i for i in at if i in assignments]
    if len(symbols) != count or len(set(symbols)) != count:
        return None
    tables, rows = [], []
    for name in symbols:
        try:
            expr = ast.parse(assignments[name], mode="eval").body
        except SyntaxError:
            return None
        if not isinstance(expr, ast.Subscript) or not isinstance(expr.value, ast.Name):
            return None
        index = expr.slice.elts if isinstance(expr.slice, ast.Tuple) else [expr.slice]
        array, index = expr.value.id, [ast.unparse(i) for i in index]
        if index == [slot.loop_variable, *variables]:
            tables.append(array)
        elif index == variables and sdfg.arrays[array].transient:
            tables.append(row_table(slot, array, extents))
            rows.append(array)
        else:
            return None
    if set(assignments) != set(symbols):
        return None
    target_dims = [at.index(s) for s in symbols]
    if any(v not in of for v in variables):
        return None
    addend_dims = [of.index(v) for v in variables]
    match = AdjacencyScatter(
        state, slot, entity, [reads[0], write], addend, target_dims, addend_dims, symbols, tables, rows
    )
    return match if consistent(match, degree, extents) else None


def consistent(match: AdjacencyScatter, degree: symbolic.SymbolicType, extents: list) -> bool:
    """Whether ``match``'s tables, target and addend all span the entity set its loops run, nothing else of the slot
    loop touches the target, and the addend does not change with the slot."""
    sdfg = match.state.sdfg
    loop_names = {match.slot.loop_variable, *(loop.loop_variable for loop in match.entity), *match.symbols}
    written = loop_analysis.written_names(sdfg)
    for table in match.tables:
        desc = sdfg.arrays.get(table) if table is not None else None
        if desc is None or desc.transient or table in written or desc.dtype not in dtypes.INTEGER_TYPES:
            return False
        if len(desc.shape) != len(extents) + 1 or not same(desc.shape[0], degree):
            return False
        if not all(same(s, e) for s, e in zip(desc.shape[1:], extents)):
            return False
    shapes = [sdfg.arrays[e.data.data].shape for e in (match.target[1], match.addend)]
    for shape, dims in zip(shapes, (match.target_dims, match.addend_dims)):
        if not all(same(shape[d], e) for d, e in zip(dims, extents)):
            return False
    for edge, dims in ((match.target[1], match.target_dims), (match.addend, match.addend_dims)):
        rest = [r[0] for d, r in enumerate(edge.data.subset.ndrange()) if d not in dims]
        if any(loop_names.intersection(symbolic.free_symbol_names([r])) for r in rest):
            return False
    target, addend = match.target[1].data.data, match.addend.data.data
    accesses = [n for s in match.slot.states() for n in s.data_nodes() if n.data == target]
    if len(accesses) != 2 or addend == target or addend in match.tables:
        return False
    return movable(match)


def movable(match: AdjacencyScatter) -> bool:
    """Whether the slot loop can move innermost: its body is the entity loops, after at most one state of copies
    that, but for the row copies, do not change with the slot, into transients only the slot loop reads; the
    addend is written by none of the loops."""
    slot, sdfg = match.slot, match.state.sdfg
    loops = [slot, *match.entity]
    if (
        any(loop.inverted or loop.known_parallel for loop in loops)
        or len({l.update_before_condition for l in loops}) > 1
    ):
        return False
    copies = [b for b in slot.nodes() if b is not match.entity[0]]
    if len(copies) > 1 or any(not isinstance(b, SDFGState) or b is not slot.start_block for b in copies):
        return False
    inside = {id(s) for s in slot.states()}
    for state in copies:
        edges = state.edges()
        if any(not isinstance(n, nodes.AccessNode) for n in state.nodes()):
            return False
        if any(not isinstance(e.src, nodes.AccessNode) or state.in_degree(e.src) > 0 for e in edges):
            return False
        for edge in edges:
            name = edge.dst.data
            if name in match.rows:
                continue
            if not sdfg.arrays[name].transient or slot.loop_variable in edge.data.free_symbols:
                return False
            if edge.src.data in loop_analysis.written_names(slot):
                return False
            outside = [s for s in sdfg.states() if id(s) not in inside and any(n.data == name for n in s.data_nodes())]
            if outside:
                return False
    written = loop_analysis.written_names(match.entity[0])
    return match.addend.data.data not in written


def declared(sdfg: SDFG, tables: list[str]) -> bool:
    """Whether ``tables`` (block table first) are declared a symmetric adjacency."""
    blocks = tables[0] if len(tables) == 2 else None
    return any(
        f.kind is symbolic.PremiseKind.SYMMETRIC_ADJACENCY and f.segments == blocks
        for f in sdfg.data_assumptions(tables[-1])
    )


def swap(match: AdjacencyScatter) -> None:
    """Store into the entity's own element, read the addend at the neighbour, and run the slots innermost: each
    entity sums its neighbours in slot order, one store per entity and no conflict between entities."""
    slot, sdfg = match.slot, match.state.sdfg
    variables = [loop.loop_variable for loop in match.entity]
    for edge, dims, values in (
        *((e, match.target_dims, variables) for e in match.target),
        (match.addend, match.addend_dims, match.symbols),
    ):
        index = points(edge.data)
        for d, v in zip(dims, values):
            index[d] = v
        edge.data = Memlet(f"{edge.data.data}[{', '.join(index)}]")
    # The neighbours come straight from the tables, whose row copies go
    for edge in match.entity[-1].in_edges(match.state):
        for name, table in zip(match.symbols, match.tables):
            edge.data.assignments[name] = f"{table}[{', '.join([slot.loop_variable, *variables])}]"
    region = slot.parent_graph
    addend = match.addend.data.data
    for state in [b for b in slot.nodes() if b is not match.entity[0]]:
        # A whole copy the addend is read from is read at its source instead: the copy cannot follow the indirect
        # read into a perfect nest, and would keep the entity loops apart from the loop around them
        for edge in [e for e in state.edges() if e.dst.data == addend]:
            element = None
            source = edge.data.subset if edge.data.data == edge.src.data else edge.data.other_subset
            if source is not None:
                ranges = source.ndrange()
                ranged = [d for d, r in enumerate(ranges) if r[0] != r[1]]
                at = points(match.addend.data)
                if (
                    len(ranged) == len(at)
                    and all(ranges[d][2] == 1 for d in ranged)
                    and all(same(ranges[d][1] - ranges[d][0] + 1, e) for d, e in zip(ranged, sdfg.arrays[addend].shape))
                ):
                    index = [symbolic.symstr(r[0]) for r in ranges]
                    for d, i in zip(ranged, at):
                        index[d] = f"({index[d]}) + ({i})"
                    element = f"{edge.src.data}[{', '.join(index)}]"
            if element is not None:
                match.addend.src.data = edge.src.data
                match.addend.data = Memlet(element)
                state.remove_node(edge.dst)
        for node in [n for n in state.data_nodes() if n.data in match.rows]:
            state.remove_node(node)
        for node in [n for n in state.data_nodes() if state.degree(n) == 0]:
            state.remove_node(node)
        slot.remove_node(state)
        slot.start_block = slot.node_id(match.entity[0])
        if not state.nodes():
            continue
        # The other copies do not change with the slot: they run once, before the loops
        was_start = region.start_block is slot
        region.add_node(state)
        for edge in list(region.in_edges(slot)):
            region.remove_edge(edge)
            region.add_edge(edge.src, state, edge.data)
        region.add_edge(state, slot, dace.InterstateEdge())
        if was_start:
            region.start_block = region.node_id(state)
    # Rotate the headers: the slot loop takes the outer entity loop's, ..., the innermost entity loop the slot's
    loops = [slot, *match.entity]
    headers = [(l.loop_variable, l.init_statement, l.loop_condition, l.update_statement) for l in loops]
    for loop, header in zip(loops, headers[1:] + headers[:1]):
        loop.loop_variable, loop.init_statement, loop.loop_condition, loop.update_statement = header


def blocked_check_sdfg(degree, blocks, nproma, btype: dtypes.typeclass, itype: dtypes.typeclass) -> SDFG:
    """Adds to ``bad[0]`` the slots of ``(blk, idx)`` that name an entity out of range, or a neighbour listed a
    different number of times in the two directions. The caller zeroes ``bad[0]``: a zero inside the nest next to
    the sum would make memlet propagation give the nest's border memlet the sum's WCR, and the zero an update."""

    def check(bad: dace.int64[1], blk: btype[degree, blocks, nproma], idx: itype[degree, blocks, nproma]):
        for b, p in dace.map[0:blocks, 0:nproma]:
            miss = 0
            for k in range(degree):
                fb = blk[k, b, p]
                fp = idx[k, b, p]
                if fb < 0 or fb >= blocks or fp < 0 or fp >= nproma:
                    miss = miss + 1
                else:
                    there = 0
                    back = 0
                    for m in range(degree):
                        if blk[m, b, p] == fb and idx[m, b, p] == fp:
                            there = there + 1
                        if blk[m, fb, fp] == b and idx[m, fb, fp] == p:
                            back = back + 1
                    if there != back:
                        miss = miss + 1
            bad[0] += miss

    return dace.program(check).to_sdfg(simplify=True)


def flat_check_sdfg(degree, count, itype: dtypes.typeclass) -> SDFG:
    """:func:`blocked_check_sdfg` of a table over one entity coordinate."""

    def check(bad: dace.int64[1], idx: itype[degree, count]):
        for e in dace.map[0:count]:
            miss = 0
            for k in range(degree):
                f = idx[k, e]
                if f < 0 or f >= count:
                    miss = miss + 1
                else:
                    there = 0
                    back = 0
                    for m in range(degree):
                        if idx[m, e] == f:
                            there = there + 1
                        if idx[m, f] == e:
                            back = back + 1
                    if there != back:
                        miss = miss + 1
            bad[0] += miss

    return dace.program(check).to_sdfg(simplify=True)


def guard_host(match: AdjacencyScatter) -> LoopRegion:
    """The outermost loop around ``match``'s slot loop that keeps its tables and their extents, before which its
    symmetry check is computed once."""
    sdfg = match.state.sdfg
    bounds = symbolic.free_symbol_names(list(sdfg.arrays[match.tables[-1]].shape))
    hosts = [pointer_check_host(match.slot, table, bounds) for table in match.tables]
    host = match.slot
    while host not in hosts:
        host = host.parent_graph
    return host


def symmetry_guard(match: AdjacencyScatter) -> tuple[str, LoopRegion]:
    """The condition that the tables are a symmetric adjacency, and the outermost loop around the scatter that keeps
    the tables and their extents, before which it is computed once."""
    sdfg = match.state.sdfg
    shape = sdfg.arrays[match.tables[-1]].shape
    host = guard_host(match)
    region: ControlFlowRegion = host.parent_graph
    count = sdfg.find_new_symbol(f"{match.tables[-1]}_asymmetric")
    sdfg.add_symbol(count, dtypes.int64)
    total = sdfg.add_array(f"{count}_total", [1], dtypes.int64, transient=True, find_new_name=True)[0]
    state = region.add_state_before(
        host, f"{count}_check", is_start_block=region.start_block is host, assignments={count: f"{total}[0]"}
    )
    span = ", ".join(f"0:{symbolic.symstr(s)}" for s in shape)
    tables = {name: f"{table}[{span}]" for name, table in zip(("blk", "idx")[-len(match.tables) :], match.tables)}
    types = [sdfg.arrays[t].dtype for t in match.tables]
    inner = blocked_check_sdfg(*shape, *types) if len(match.tables) == 2 else flat_check_sdfg(*shape, *types)
    for entry in [n for n, parent in inner.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]:
        entry.specialization_hint = (
            f"runtime check: one pass over the neighbour tables {', '.join(match.tables)} (O(entities * degree^2)) "
            f"counts the slots out of range or listed a different number of times in the two directions into {count}"
        )
    zero = region.add_state_before(state, f"{count}_zero", is_start_block=region.start_block is state)
    seed = zero.add_tasklet("zero", {}, {f"{count}_seed"}, f"{count}_seed = 0")
    zero.add_edge(seed, f"{count}_seed", zero.add_write(total), None, Memlet(f"{total}[0]"))
    node = state.add_nested_sdfg(inner, dict.fromkeys(tables), dict.fromkeys({"bad": f"{total}[0]"}))
    for conn, bind in tables.items():
        state.add_edge(state.add_read(bind.split("[")[0]), None, node, conn, Memlet(bind))
    for conn, bind in {"bad": f"{total}[0]"}.items():
        state.add_edge(node, conn, state.add_write(bind.split("[")[0]), None, Memlet(bind))
    return f"{count} == 0", host


def symmetric_case(loop: LoopRegion, sdfg: SDFG) -> AdjacencyScatter | None:
    """The undeclared scatter in ``loop`` whose symmetry check is computed before ``loop`` itself, else ``None``."""
    for state in list(loop.states()):
        match = adjacency_scatter(state, 2) or adjacency_scatter(state, 1)
        if match is not None and guard_host(match) is loop and not declared(sdfg, match.tables):
            return match
    return None


def symmetric_hypothesis(loop: LoopRegion, sdfg: SDFG) -> list[Fact] | None:
    """``[]`` when ``loop`` hosts an undeclared symmetric scatter (the hoisted check justifies the gather alone)."""
    return [] if symmetric_case(loop, sdfg) is not None else None


def symmetric_check(loop: LoopRegion, sdfg: SDFG) -> str | None:
    """The symmetry condition checked before ``loop``; ``None`` when ``loop`` hosts no guarded scatter."""
    match = symmetric_case(loop, sdfg)
    return symmetry_guard(match)[0] if match is not None else None


def symmetric_rewrite(par_loop: LoopRegion, owner: SDFG) -> bool:
    """Gather the clone's scatters through the checked tables; return whether it gathered."""
    del owner
    found = [
        m for s in list(par_loop.states()) if (m := adjacency_scatter(s, 2) or adjacency_scatter(s, 1)) is not None
    ]
    if not found:
        raise ValueError(f"{par_loop.label}: the copy lost its neighbour scatter")
    tables = found[0].tables
    hint = HINT.format(provenance="guarded", tables=", ".join(tables), target=found[0].target[1].data.data)
    for match in found:
        if match.tables == tables:
            swap(match)
            match.entity[0].specialization_hint = hint
    return True


def symmetric_declared(loop: LoopRegion) -> bool:
    """Gather in place each declared scatter whose slot loop is ``loop``; return whether one gathered."""
    done = False
    for state in list(loop.states()):
        match = adjacency_scatter(state, 2) or adjacency_scatter(state, 1)
        if match is not None and match.slot is loop and declared(loop.sdfg, match.tables):
            hint = HINT.format(provenance="declared", tables=", ".join(match.tables), target=match.target[1].data.data)
            swap(match)
            match.entity[0].specialization_hint = hint
            done = True
    return done


#: Scatters through a symmetric neighbour table gather on a hoisted O(entities * degree^2) symmetry check;
#: declared ones gather in place (``symmetric_declared``).
SYMMETRIC_ADJACENCY_ROW = Contract(
    name="symmetric_adjacency",
    fact=FactKind.SYMMETRIC_ADJACENCY,
    hypothesis=symmetric_hypothesis,
    check=symmetric_check,
    rewrite=symmetric_rewrite,
)


def constraint_owner(sdfg: SDFG) -> SDFG:
    """The top-level SDFG above ``sdfg``: the owner lifts and the reduction run under."""
    owner = sdfg
    while owner.parent_sdfg is not None:
        owner = owner.parent_sdfg
    return owner


def context_refusal(context: ContractContext | None, loop: LoopRegion) -> Any:
    """This run's ``ParallelizeLoops`` refusal of ``loop``, or ``None`` with no record."""
    return None if context is None or context.refusals is None else context.refusals.get(loop)


def carried_case(loop: LoopRegion, context: ContractContext | None) -> CarriedDistance | None:
    """The loop's carried distance when versioning on it makes it parallel."""
    # avoid an import cycle (parallelize_loops reaches versioning through the pipeline)
    from dace.transformation.passes.parallelization.parallelize_loops import loop_parallelizes

    refusal = context_refusal(context, loop)
    if refusal is not None and refusal.kind not in (
        Refusal.CARRIED_DEPENDENCE,
        Refusal.PINNED,
        Refusal.OVERLAPPING_WRITES,
        # A map's edge holds the hull of two writes a distance apart, which reads as one non-unique write
        Refusal.NON_UNIQUE_WRITE,
    ):
        return None
    distance = carried_distance(loop)
    if distance is None or (loop.pinned_sequential and guarded_by(loop, distance.condition)):
        return None
    pinned = loop.pinned_sequential
    if refusal is None and not pinned and loop_parallelizes(loop, LoopToMap()):
        return None
    # The write is one-to-one and the check rules out the read meeting another iteration's write
    probe = LoopToMap()
    probe.contract_arrays = probe.contract_reads = frozenset({distance.array})
    loop.pinned_sequential = False
    try:
        accepted = loop_parallelizes(loop, probe)
    finally:
        loop.pinned_sequential = pinned
    return distance if accepted else None


def pointer_fact(loop: LoopRegion, pointer: str) -> tuple[Fact, str, str]:
    """``(fact, lo, high)``: ``pointer`` nondecreasing on the descendant count's range."""
    first, last = loop_analysis.get_init_assignment(loop), loop_analysis.get_loop_end(loop)
    low, high = symbolic.symstr(first), symbolic.symstr(last + 1)
    fact = (
        pointer,
        symbolic.Premise(
            FactKind.NONDECREASING,
            symbolic.pystr_to_symbolic(low),
            symbolic.pystr_to_symbolic(high),
            source=symbolic.PremiseSource.INFERRED,
            origin="runtime check",
        ),
    )
    return fact, low, high


def pointer_case(loop: LoopRegion, sdfg: SDFG, context: ContractContext | None) -> tuple[str, frozenset[str]] | None:
    """``(pointer, targets)`` when the loop writes only ``pointer[n] .. pointer[n + 1]`` per iteration."""
    # avoid an import cycle (parallelize_loops reaches versioning through the pipeline)
    from dace.transformation.passes.parallelization.parallelize_loops import loop_parallelizes

    refusal = context_refusal(context, loop)
    if refusal is not None and refusal.kind not in (Refusal.NON_UNIQUE_WRITE, Refusal.OVERLAPPING_WRITES):
        return None
    segments = segment_write(loop, sdfg)
    if segments is None:
        return None
    pointer, targets = segments
    if refusal is None and loop_parallelizes(loop, LoopToMap()):
        return None
    probe = LoopToMap()
    probe.contract_arrays = frozenset(targets)
    if not loop_parallelizes(loop, probe):
        return None
    return pointer, frozenset(targets)


def invariant_case(loop: LoopRegion, context: ContractContext | None) -> tuple[int, str] | None:
    """``(position, condition)`` of the one-branch conditional storing what kept ``loop`` a loop."""
    # avoid an import cycle (parallelize_loops reaches versioning through the pipeline)
    from dace.transformation.passes.parallelization.parallelize_loops import loop_parallelizes

    refusal = context_refusal(context, loop)
    if refusal is None:
        # Cheap structural filter first: a loop without a one-branch conditional is never a candidate
        if not any(
            isinstance(block, ConditionalBlock) and len(block.branches) == 1 for block in loop.all_control_flow_blocks()
        ):
            return None
        probe = LoopToMap()
        if loop_parallelizes(loop, probe):
            return None
        refusal = probe.last_refusal
    if refusal is None or refusal.kind is not Refusal.NON_UNIQUE_WRITE or not refusal.container:
        return None
    found = invariant_branch_storing(loop, refusal.container)
    if found is None:
        return None
    probe = LoopToMap()
    probe.contract_arrays = probe.contract_reads = frozenset({refusal.container})
    if not loop_parallelizes(loop, probe):
        return None
    return found


def stride_case(loop: LoopRegion, sdfg: SDFG, context: ContractContext | None) -> tuple[str, frozenset[str]] | None:
    """``(condition, targets)`` of the symbolic-stride injective write, when it is the only blocker."""
    # avoid an import cycle (parallelize_loops reaches versioning through the pipeline)
    from dace.transformation.passes.parallelization.parallelize_loops import loop_parallelizes

    refusals = None if context is None else context.refusals
    refusal = context_refusal(context, loop)
    if refusals is not None and (refusal is None or refusal.kind is not Refusal.NON_UNIQUE_WRITE):
        return None
    condition = symbolic_stride_condition(loop, sdfg)
    if condition is None:
        return None
    # Confirm the only blocker is the constrained condition: LoopToMap refuses it outright but accepts
    # with conflicts waived on the strided targets alone; any other write or read must prove itself.
    probe = LoopToMap()
    if refusal is None and loop_parallelizes(loop, probe):
        return None
    targets = frozenset(strided_targets(loop, sdfg))
    probe.contract_arrays = targets
    if not loop_parallelizes(loop, probe):
        return None
    return condition, targets


@dataclass(frozen=True)
class ConstraintCase:
    """Which constraint versions a loop, and its data: a carried distance, a pointer segment, the invariant
    branch's position and condition, or a symbolic-stride condition and its targets."""

    kind: str
    distance: CarriedDistance | None = None
    pointer: str | None = None
    targets: frozenset[str] = frozenset()
    position: int = -1
    condition: str = ""


def constraint_case(loop: LoopRegion, sdfg: SDFG, context: ContractContext | None) -> ConstraintCase | None:
    """The sub-cases in order (carried, pointer segment, invariant branch, symbolic stride),
    memoized in ``context`` for this loop."""
    if context is not None and id(loop) in context.cases:
        return context.cases[id(loop)]
    case: ConstraintCase | None = None
    distance = carried_case(loop, context)
    if distance is not None:
        case = ConstraintCase("carried", distance=distance)
    else:
        segments = pointer_case(loop, sdfg, context)
        if segments is not None:
            case = ConstraintCase("segment", pointer=segments[0], targets=segments[1])
        else:
            found = invariant_case(loop, context)
            if found is not None:
                case = ConstraintCase("invariant", position=found[0], condition=found[1])
            else:
                strided = stride_case(loop, sdfg, context)
                if strided is not None:
                    case = ConstraintCase("stride", condition=strided[0], targets=strided[1])
    if context is not None:
        context.cases[id(loop)] = case
    return case


def constraint_hypothesis(loop: LoopRegion, sdfg: SDFG, context: ContractContext) -> list[Fact] | None:
    """``[(pointer, NONDECREASING)]`` for a pointer-segment loop, ``[]`` for the O(1)-check sub-cases."""
    case = constraint_case(loop, sdfg, context)
    if case is None:
        return None
    if case.kind == "segment" and case.pointer is not None:
        fact, low, high = pointer_fact(loop, case.pointer)
        del low, high
        return [fact]
    return []


def constraint_check(loop: LoopRegion, sdfg: SDFG, context: ContractContext) -> str | None:
    """The condition of the chosen sub-case: a saved distance flag, the shared pointer descent count, the
    negated branch condition, or the stride inequality."""
    case = constraint_case(loop, sdfg, context)
    if case is None:
        return None
    if case.kind == "carried":
        assert case.distance is not None
        if context.assume:
            return case.distance.condition
        host = invariant_host(loop, case.distance.condition)
        if host is None:
            return case.distance.condition
        return evaluate_before(host, f"{case.distance.array}_independent", case.distance.condition)
    if case.kind == "segment" and case.pointer is not None:
        fact, low, high = pointer_fact(loop, case.pointer)
        host = assumption_host(loop, {case.pointer}, fact_names(fact[1]))
        return f"{nondecreasing_check(sdfg, host, case.pointer, low, high)} == 0"
    if case.kind == "invariant":
        return f"not ({case.condition})"
    return case.condition


def constraint_labels(loop: LoopRegion, sdfg: SDFG, context: ContractContext) -> tuple[str, str] | None:
    """The carried distance's and the pointer segment's class lines; ``None`` (generic wording) otherwise."""
    case = constraint_case(loop, sdfg, context)
    if case is not None and case.distance is not None:
        distance = case.distance
        host = None if context.assume else invariant_host(loop, distance.condition)
        flag = None
        if host is not None:
            # The flag ``constraint_check`` saved before the host loop, found by its assignment value
            for edge in loop.sdfg.all_interstate_edges(recursive=True):
                for name, value in edge.data.assignments.items():
                    if value == distance.condition:
                        flag = name
                        break
                if flag is not None:
                    break
        return distance.labels(flag, host if flag is not None else None)
    if case.kind == "segment" and case.pointer is not None:
        pointer = case.pointer
        fact, low, high = pointer_fact(loop, pointer)
        del low, high
        host = assumption_host(loop, {pointer}, fact_names(fact[1]))
        counts = sorted(
            name
            for name in loop.sdfg.symbols
            if name == f"{pointer}_descents" or name.startswith(f"{pointer}_descents_")
        )
        count = counts[0] if counts else f"{pointer}_descents"
        where = "" if host is loop else f", checked once before the {host.loop_variable} loop"
        written = ", ".join(sorted(case.targets))
        return (
            f"parallel -- the runtime check found {pointer} non-decreasing ({count} == 0{where}), so the ranges "
            f"{pointer}[n] .. {pointer}[n + 1] of different iterations n are disjoint: each iteration writes its own "
            f"elements of {written}",
            f"sequential -- the runtime check found {pointer} decreasing ({count} > 0{where}): two iterations' ranges "
            f"of {written} may overlap and the later write must win, so this arm keeps the order",
        )
    return None


def constraint_assume(loop: LoopRegion, sdfg: SDFG, context: ContractContext) -> bool:
    """Whether assuming the guard holds may specialize in place: every sub-case but the invariant branch,
    whose condition is program logic the caller never asserted."""
    case = constraint_case(loop, sdfg, context)
    return case is not None and case.kind != "invariant"


def constraint_rewrite(par_loop: LoopRegion, owner: SDFG) -> bool:
    """Lift the clone proven; an invariant-branch clone first drops the branch it runs without."""
    del owner
    if carried_distance(par_loop) is None and segment_write(par_loop, par_loop.sdfg) is None:
        found = invariant_case(par_loop, None)
        if found is not None:
            drop_block(list(par_loop.all_control_flow_blocks())[found[0]])
    # avoid an import cycle (parallelize_loops reaches versioning through the pipeline)
    from dace.transformation.passes.parallelization.parallelize_loops import parallelize_loop

    return parallelize_loop(constraint_owner(par_loop.sdfg), par_loop, proven=True)


def constraint_finalize(conditional: ConditionalBlock, condition: str, owner: SDFG, context: ContractContext) -> None:
    """Lift the zero-stride fallback to a parallel reduction, when reductions lift (stride sub-case only:
    every other condition fails ``zero_stride_symbol`` and restores the fallback untouched)."""
    del owner
    if context.lift_reductions and zero_stride_symbol(condition) is not None:
        lift_zero_stride_reduction(conditional, condition, constraint_owner(conditional.sdfg))


#: Loops parallel only under an algebraic constraint (a symbolic stride, a carried distance, a monotone
#: pointer, or an invariant storing branch) version on that constraint; see ``constraint_case``.
CONSTRAINT_ROW = Contract(
    name="constraint",
    fact=FactKind.NONDECREASING,
    hypothesis=constraint_hypothesis,
    check=constraint_check,
    rewrite=constraint_rewrite,
    labels=constraint_labels,
    uses_context=True,
    pin=True,
    assume=constraint_assume,
    finalize=constraint_finalize,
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

    #: The contract rows, cheapest check first.
    contracts: tuple[Contract, ...] = (
        DISJOINT_SEGMENTS_ROW,
        COLUMN_INJECTIVE_ROW,
        LEVEL_SCHEDULE_ROW,
        SEGMENT_CONFINED_ROW,
        ZERO_TAIL_ROW,
        SYMMETRIC_ADJACENCY_ROW,
        CONSTRAINT_ROW,
    )

    guards = properties.Property(
        dtype=bool, default=True, desc="Version behind checks; False maps declared nests only."
    )
    columns = properties.Property(dtype=bool, default=True, desc="Version corner nests on column checks.")
    disjoint = properties.Property(dtype=bool, default=True, desc="Version nests on disjointness checks.")
    segments = properties.Property(dtype=bool, default=True, desc="Version segment-confined loops behind entry guards.")
    tails = properties.Property(dtype=bool, default=True, desc="Cut loops at the first zero of a zero-tail weight.")
    levels = properties.Property(dtype=bool, default=True, desc="Version row loops on level-schedule checks.")
    symmetric = properties.Property(dtype=bool, default=True, desc="Gather scatters through symmetric tables.")
    constraints = properties.Property(
        dtype=bool, default=True, desc="Version loops parallel only under an algebraic constraint."
    )
    assume_constraints = properties.Property(
        dtype=bool,
        default=False,
        desc="Assume every constraint holds: emit only the parallel form (no if-else fallback).",
    )
    lift_reductions = properties.Property(
        dtype=bool, default=True, desc="Lift a zero-stride fallback to a parallel reduction."
    )

    def __init__(
        self,
        guards: bool = True,
        columns: bool = True,
        disjoint: bool = True,
        segments: bool = True,
        tails: bool = True,
        levels: bool = True,
        symmetric: bool = True,
        constraints: bool = True,
        assume_constraints: bool = False,
        lift_reductions: bool = True,
    ) -> None:
        super().__init__()
        self.guards = guards
        self.columns = columns
        self.disjoint = disjoint
        self.segments = segments
        self.tails = tails
        self.levels = levels
        self.symmetric = symmetric
        self.constraints = constraints
        self.assume_constraints = assume_constraints
        self.lift_reductions = lift_reductions

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> set[type[ppl.Pass] | ppl.Pass]:
        return set()

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: how many loops were versioned, or ``None`` if none were."""
        versioned = 0
        # Declared nests need no check, even when guards are off: corner nests interchange, all-declared
        # segment-confined loops lift in place; with guards off a declared zero tail cuts in place instead,
        # and declared symmetric scatters gather in place.
        if self.columns or self.segments or self.tails or self.symmetric:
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
                    elif self.tails and not self.guards and tail_declared(loop):
                        versioned += 1
                    elif self.symmetric and symmetric_declared(loop):
                        versioned += 1
        if not self.guards:
            return versioned or None
        # avoid an import cycle (parallelize_loops reaches versioning through the pipeline)
        from dace.transformation.passes.parallelization.parallelize_loops import REFUSALS

        context = ContractContext(
            refusals=pipeline_results.get(REFUSALS) if pipeline_results else None,
            assume=self.assume_constraints,
            lift_reductions=self.lift_reductions,
        )
        # (contract, table, fact) -> the emitted checks, with the host each dominates: one check per container,
        # shared by every loop it covers. O(1) checks emit nothing and skip this sharing.
        checks: dict[tuple[str, str], list[tuple[ControlFlowBlock, str]]] = {}
        for sd in sdfg.all_sdfgs_recursive():
            for region in list(sd.all_control_flow_regions()):
                if not (isinstance(region, LoopRegion) and region.loop_variable):
                    continue
                loop = region
                # A loop inside a loop versioned above sits in the copy left behind, no longer in the SDFG
                if not attached(loop, sd):
                    continue
                for contract in self.contracts:
                    # A pinned fallback reaches only the constraint row (its carried distance re-versions it).
                    if loop.pinned_sequential and contract is not CONSTRAINT_ROW:
                        continue
                    # Each pipeline site keeps its rows only: the corner row runs once, early.
                    if contract is COLUMN_INJECTIVE_ROW and not self.columns:
                        continue
                    if contract is DISJOINT_SEGMENTS_ROW and not self.disjoint:
                        continue
                    if contract is SEGMENT_CONFINED_ROW and not self.segments:
                        continue
                    if contract is ZERO_TAIL_ROW and not self.tails:
                        continue
                    if contract is LEVEL_SCHEDULE_ROW and not self.levels:
                        continue
                    if contract is SYMMETRIC_ADJACENCY_ROW and not self.symmetric:
                        continue
                    if contract is CONSTRAINT_ROW and not self.constraints:
                        continue
                    assumed = (
                        contract.hypothesis(loop, loop.sdfg, context)
                        if contract.uses_context
                        else contract.hypothesis(loop, loop.sdfg)
                    )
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
                            condition = (
                                contract.check(loop, loop.sdfg, context)
                                if contract.uses_context
                                else contract.check(loop, loop.sdfg)
                            )
                            if condition is None:
                                continue
                            checks.setdefault(key, []).append((host, condition))
                    else:
                        if contract.check is None:
                            continue
                        condition = (
                            contract.check(loop, loop.sdfg, context)
                            if contract.uses_context
                            else contract.check(loop, loop.sdfg)
                        )
                        if condition is None:
                            continue
                    labels = None
                    if contract.labels is not None:
                        labels = (
                            contract.labels(loop, loop.sdfg, context)
                            if contract.uses_context
                            else contract.labels(loop, loop.sdfg)
                        )
                    conditional = specialize_loop_under_condition(
                        loop,
                        condition,
                        rewrite_callback(contract.rewrite),
                        loop.sdfg,
                        assume=bool(
                            context.assume and contract.assume is not None and contract.assume(loop, loop.sdfg, context)
                        ),
                        pin=contract.pin,
                        premise=assumed[0] if assumed else None,
                        labels=labels,
                    )
                    if conditional is not None and contract.finalize is not None:
                        contract.finalize(conditional, condition, loop.sdfg, context)
                    # Nests sharing one check stay adjacent, and fusable, on both arms.
                    if conditional is not None:
                        fold_into_previous(conditional)
                    versioned += 1
                    break
        return versioned or None
