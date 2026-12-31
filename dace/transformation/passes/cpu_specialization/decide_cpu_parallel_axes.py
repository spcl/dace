# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""CPU specialization's one decision on parallel axes: which maps share their iterations out over the OpenMP team,
over which of their axes, and which run sequentially.

Canonicalization leaves the canonical parallel form with every schedule unset (``Default``). This
pass decides every CPU map's schedule, top-down, before schedule inference: the verdict for a map depends on its
body (a few-trip map hands the team to its body maps), so it cannot be made after inference has pinned every
nested map ``Sequential``. A map with an enclosing map runs sequentially, as inference would make it; at the top
level, in order:

1. **A one- or few-trip map.** A map of at most one iteration is a guard rather than a loop; one of fewer
   iterations than a team has threads (:func:`few_trips`) leaves threads idle when a map in its body shares out
   more (:func:`wider`). Either runs sequentially and its body maps become the top-level ones: the peeled first
   vertical level of ``cloudsc_monolith``, and ``newdxx_g``'s map over 5 atoms around its ``ngms`` maps.
   A map of unknown length that only reduces what maps in its body each own the elements of (contour_integral's
   ``Tz[i, j] += zz[n] * Ham[n, i, j]`` over ``n``) is versioned: on no more iterations than threads it runs
   sequentially and those maps share out, without a copy or an atomic (:func:`owning_body_maps`). It also runs
   sequentially when the buffers an iteration fills, divided by the threads, exceed
   ``compiler.max_stack_array_size`` (a convolution's product over the whole batch, per tap of its kernel): every
   thread would hold them all.
2. **A reducing map.** A map whose write-conflict-resolved outputs are indexed by some of its axes shares those
   out, all of them (an OpenMP ``collapse``), and walks the reduced ones in an inner sequential map, so no write
   needs an atomic (tsvc ``s176``: 7.1 s of ``omp atomic`` against numba's 1.0 s; gem's blocks and points). When
   those axes are all ``SMALL`` and a reduced one is not, the split is inverted: the indexing axes become the outer
   sequential loop and the reduced axes the parallel map, whose write becomes an OpenMP ``reduction`` (ICON's
   ``max_abs_vcfl[blk]``).
3. **A small map.** A map whose own iteration count (with the sequential maps it pins) is small
   (:func:`small_count`) runs sequentially.
4. **A data segment under a long loop.** A map whose range starts and ends at values read from data (a CSR row,
   ``indptr[k]:indptr[k + 1]``), or whose extent each outer iteration reads from data (``0:cnt``), inside a
   sequential loop runs a handful of iterations per outer one: a derived ``SMALL`` extent. ilu0's elimination forked
   once per row over a row of about ten: 1.5 s against numba's sequential 11 ms; amg_setup's per-row gather, 9.5 s
   against 0.55 s. A short loop does not count (a level loop of 15 trips, :func:`short_loop`): each of its trips
   reads a whole level, not a handful.

Every other top-level map runs in parallel. A symbolic count over SDFG argument symbols gets a runtime OpenMP ``if``
clause, so an extent that turns out small takes the serial branch while a large one still uses the team. An enclosing
loop alone is no reason
against it: a region entered ``E`` times costs ``E * (fork + work/P)`` against ``E * work``, so ``E`` cancels (npbench
``cavity_flow``'s 1,044,484-element pressure map). A ``CPU_Multicore`` map inside a parallel one (a schedule set before this pass)
runs sequentially: one region opens one OpenMP team level. Last, a parallel map's leading ``SMALL`` axes are shared
out with the first larger one (``collapse(2)`` for ``(b, k, i)`` with ``b`` small), keeping the axis order
(:func:`~dace.transformation.helpers.share_out_past_leading_small_axes`), and a map without a reduced output
collapses its leading axes until they provably fill the team, its innermost axis excepted
(:func:`collapse_leading_axes`).

A copy / memset node here follows :func:`~dace.libraries.standard.helper.is_reentered_cpu_transfer`, as its
implementation selection does (:func:`~dace.libraries.standard.helper.transfer_runs_on_one_core`).
"""

import copy
from collections.abc import Callable, Collection
from typing import Any

import sympy

from dace import SDFG, cpf_lowering, data, dtypes, properties, subsets, symbolic
from dace.config import Config
from dace.libraries.standard.helper import is_reentered_cpu_transfer
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.libraries.standard.nodes.fill import FillLibraryNode
from dace.memlet import Memlet
from dace.sdfg import nodes, propagation
from dace.sdfg.graph import MultiConnectorEdge, SubgraphView
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, SDFGState, SymbolResolver
from dace.symbolic_facts import SMALL_CONSTANT_EXTENT
from dace.transformation import helpers
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow import MapCollapse, MapDimShuffle, MapExpansion, StripMining
from dace.transformation.dataflow.wcr_conversion import enclosing_map_ranges, outer_maps_vary_index
from dace.transformation.helpers import (
    collapsed_dimensions,
    get_parent_map_and_loop_scopes,
    nest_state_subgraph,
    share_out_past_leading_small_axes,
    small_map_axes,
)
from dace.transformation.interstate.loop_to_map import problem_sized
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.analysis.loop_analysis import innermost_loop
from dace.transformation.passes.analysis.owner_axes import (
    injective_scatter_params,
    injective_scatters,
    one_position,
    owned_by_iteration,
    reduction_output_params,
    rows_owned,
    writes_meet,
)
from dace.transformation.passes.canonicalize import libnode_parallelism
from dace.transformation.passes.canonicalize.annotate_loop_kinds import parallel_hint
from dace.transformation.passes.canonicalize.libnode_parallelism import (
    libnode_reads_data_segment,
    serial_on_loop_reentry,
)
from dace.transformation.passes.cpu_specialization.machine import ITERATIONS_PER_THREAD, give_team, topology
from dace.transformation.passes.cpu_specialization.supply_num_threads import SupplyNumThreads
from dace.transformation.passes.loop_specialization import version_block
from dace.transformation.passes.minimize_access_strides import access_begins, as_basic, strided_accesses
from dace.transformation.passes.privatize_transients import (
    interior_transients_to_privatize,
    privatize_interior_transients,
)
from dace.transformation.passes.split_reduced_axes import mark_nonatomic, split_off_reduced_axes

#: Schedules a CPU map or library node still parallelizes under. ``Default`` is included because
#: canonicalization leaves the schedule unset: codegen infers it, and a top-level ``Default`` map
#: becomes ``CPU_Multicore``. Anything else (GPU schedules, ``Unrolled``, ``CPU_Persistent``) is
#: someone else's decision and is left untouched.
CPU_PARALLEL_SCHEDULES = (dtypes.ScheduleType.Default, dtypes.ScheduleType.CPU_Multicore)

#: Schedules of a map nested in a CPU map that make it run sequentially: ``Sequential``, and ``Default``, which
#: schedule inference resolves to ``Sequential`` under any CPU map (``dtypes.SCOPEDEFAULT_SCHEDULE``).
SEQUENTIAL_UNDER_A_MAP = (dtypes.ScheduleType.Default, dtypes.ScheduleType.Sequential)


#: What a map made sequential here adds to its ``parallel`` class line, so the rendered loop -- which loses its
#: pragma -- says why. Each rule fills in its own reason; the loop stays ``parallel``, because it is.
SEQUENTIAL_ON_CPU = cpf_lowering.NOT_PARALLELIZED + "{reason}"
#: The renderer appends the name of the enclosing loop, which the generator names last.
NESTED_REASON = "inside parallel loop"
SMALL_REASON = "{count} iterations, too short to pay for a fork"
ONE_TRIP_REASON = "at most one iteration"
FEW_TRIPS_REASON = "only {count} iterations; the parallel loops inside it use the threads"
DATA_SEGMENT_REASON = "its range {begin}:{end} is read from data inside a sequential loop"


def pinned_inner_trips(entry: nodes.MapEntry, children: dict[Any, list[nodes.Node]]) -> Any:
    """The iterations of the sequential maps in ``entry``'s body, nested ones multiplied and siblings added:
    ``Sequential`` ones (a reduced axis split off) and the unscheduled ones a parallel ``entry`` makes sequential. The
    region ``entry`` opens pays for them."""
    trips = [
        child.map.range.num_elements() * pinned_inner_trips(child, children)
        for child in children[entry]
        if isinstance(child, nodes.MapEntry) and child.map.schedule in SEQUENTIAL_UNDER_A_MAP
    ]
    # A fill beside the body's map once made this 1: velocity's level loop (nlev = 90 < 256) then ran on one thread
    return sum(trips) if trips else 1


def set_parallel_work_guard(state: SDFGState, entry: nodes.MapEntry, count: Any, facts: symbolic.Facts) -> bool:
    """Let a symbolic map use a team only when its runtime work reaches :data:`PARALLEL_MIN_WORK_PER_REGION`.

    :returns: Whether it ever may (:func:`~dace.transformation.passes.cpu_specialization.machine.give_team`)."""
    min_work = libnode_parallelism.PARALLEL_MIN_WORK_PER_REGION
    can_guard = (
        symbolic.issymbolic(count)
        and {str(free) for free in sympy.sympify(count).free_symbols} <= state.sdfg.symbols.keys()
    )
    if can_guard:
        return give_team(entry.map, count, min_work, facts)
    entry.map.omp_parallel_if = None
    return True


def note_sequential(state: SDFGState, entry: nodes.MapEntry, reason: str) -> None:
    """Make ``entry``'s map ``Sequential`` and add the reason under its class line; a map without one (made after the
    labels, as a lifted reduction is) gets the line the labels would give it, a reduction where it accumulates."""
    first, newline, notes = (entry.specialization_hint or parallel_hint(state, entry, [])).partition("\n")
    entry.map.schedule = dtypes.ScheduleType.Sequential
    entry.specialization_hint = f"{first}{SEQUENTIAL_ON_CPU.format(reason=reason)}{newline}{notes}"


def without_sequential_note(hint: str | None) -> str | None:
    """``hint`` without the :data:`SEQUENTIAL_ON_CPU` reason, for a map a later pass shares out after all."""
    first, newline, notes = (hint or "").partition("\n")
    return f"{first.split(cpf_lowering.NOT_PARALLELIZED)[0]}{newline}{notes}" or None


def data_derived(sdfg: SDFG, names: set[str], seen: set[tuple[int, str]] | None = None) -> bool:
    """Whether one of ``names`` is a container of ``sdfg``, or a symbol assigned from one: on an interstate edge
    of ``sdfg``, or through the mapping of the nested SDFG node holding it, transitively."""
    seen = set() if seen is None else seen
    for name in names:
        if (id(sdfg), name) in seen:
            continue
        seen.add((id(sdfg), name))
        if name in sdfg.arrays:
            return True
        for edge in sdfg.all_interstate_edges():
            value = edge.data.assignments.get(name)
            if value is not None and data_derived(
                sdfg, set(map(str, symbolic.free_symbols_and_functions(value) | symbolic.arrays(value))), seen
            ):
                return True
        node = sdfg.parent_nsdfg_node
        if node is not None and name in node.symbol_mapping:
            mapped = {str(s) for s in symbolic.pystr_to_symbolic(node.symbol_mapping[name]).free_symbols}
            if data_derived(sdfg.parent_sdfg, mapped, seen):
                return True
    return False


def in_sequential_loop(state: SDFGState) -> bool:
    """Whether a ``LoopRegion`` encloses ``state``, crossing nested-SDFG boundaries."""
    return innermost_loop(state, across_nested=True) is not None


def short_loop(loop: LoopRegion, facts: symbolic.Facts) -> bool:
    """Whether ``loop`` provably runs few trips: a ``SMALL`` or short literal count (:func:`symbolic.is_small_extent`)."""
    start, end, step = (
        loop_analysis.get_init_assignment(loop),
        loop_analysis.get_loop_end(loop),
        loop_analysis.get_loop_stride(loop),
    )
    if start is None or end is None or step is None or step != 1:
        return False
    return symbolic.is_small_extent(end - start + 1, facts)


def assigned_in_enclosing_loop(state: SDFGState, names: set[str]) -> set[str]:
    """Those of ``names`` an interstate edge inside a ``LoopRegion`` enclosing ``state`` assigns, crossing nested-SDFG
    boundaries through the symbol mapping: values that change from one outer iteration to the next."""
    sdfg = state.sdfg
    assigned = set()
    region = state.parent_graph
    while region is not None and region is not sdfg:
        if isinstance(region, LoopRegion):
            assigned |= {name for edge in region.all_interstate_edges() for name in edge.data.assignments} & names
        region = region.parent_graph
    node = sdfg.parent_nsdfg_node
    if node is not None:
        for name in names - assigned:
            if name in node.symbol_mapping:
                outer = {str(s) for s in symbolic.pystr_to_symbolic(node.symbol_mapping[name]).free_symbols}
                if assigned_in_enclosing_loop(sdfg.parent, outer):
                    assigned.add(name)
    return assigned


def data_segments(state: SDFGState, entry: nodes.MapEntry, small: frozenset[str] = frozenset()) -> list[int]:
    """The dimensions of ``entry`` whose two ends are both read from data, or whose ends name only constants,
    ``small`` sizes and values an enclosing loop's iteration reads from data (``0:cnt`` with
    ``cnt = indptr[i + 1] - indptr[i]``, ``0:order + 2 - d`` with ``d = dl[ip]``). A range a loop variable or a size
    moves (``0:i``, a chunk ``c:min(c + K, hit)``) is not one."""
    sdfg = state.sdfg
    found = []
    for dim, (begin, end, step) in enumerate(entry.map.range):
        ends = [{str(s) for s in symbolic.free_symbols_and_functions(bound)} for bound in (begin, end)]
        if all(ends) and all(data_derived(sdfg, names) for names in ends):
            found.append(dim)
            continue
        names = set().union(*ends)
        local = assigned_in_enclosing_loop(state, names)
        if (
            local
            and names - local <= small
            and all(data_derived(sdfg, {name}) or segment_counter(state, name) for name in local)
        ):
            found.append(dim)
    return found


def segment_counter(state: SDFGState, name: str) -> bool:
    """Whether ``name`` counts trips of data segments: inside the loop enclosing ``state`` every assignment to it is
    a literal or ``name + literal``, and each increment lies in a loop whose bounds are read from data (``ntouch``
    of a CSR row product), so it is no larger than those segments."""
    loop = innermost_loop(state, across_nested=True)
    if loop is None or loop.sdfg is not state.sdfg:
        return False
    symbol = symbolic.symbol(name)
    increments = 0
    for region in loop.all_control_flow_regions():
        for edge in region.edges():
            value = edge.data.assignments.get(name)
            if value is None:
                continue
            expr = symbolic.pystr_to_symbolic(value)
            if expr.is_Integer:
                continue
            if not (expr - symbol).is_Integer:
                return False
            inner = region
            while not isinstance(inner, LoopRegion):
                inner = inner.parent_graph
            bounds = (loop_analysis.get_init_assignment(inner), loop_analysis.get_loop_end(inner))
            if inner is loop or any(b is None for b in bounds):
                return False
            if not all(
                data_derived(state.sdfg, {str(s) for s in symbolic.free_symbols_and_functions(b)}) for b in bounds
            ):
                return False
            increments += 1
    return increments > 0


def small_count(count: Any, facts: symbolic.Facts) -> bool:
    """Whether an iteration count is small: :func:`symbolic.is_small_extent`, or provably bounded below
    ``SMALL_CONSTANT_EXTENT`` (a peeled ``Min(0, N - 2) + 1``), or over the thread count alone (a per-thread seam)."""
    if symbolic.is_small_extent(count, facts):
        return True
    if not symbolic.issymbolic(count):
        return False
    if one_per_thread(count):
        return True
    upper = symbolic.numeric_bounds(count)[1]
    if upper is not None and upper < SMALL_CONSTANT_EXTENT:
        return True
    return at_most_one_trip(count, lambda: facts)


def one_per_thread(count: Any) -> bool:
    """Whether an iteration count is over the thread count alone."""
    return {str(free) for free in sympy.sympify(count).free_symbols} == {symbolic.NUM_THREADS_SYMBOL}


def sequential_reason(state: SDFGState, entry: nodes.MapEntry, count: Any, facts: symbolic.Facts) -> str | None:
    """Why the host map of ``entry``, ``count`` iterations, runs on one thread: too few iterations
    (:func:`small_count`; one iteration per thread is enough where each is large work: a pass shared out blocks), or
    ranges read from data inside a sequential loop (:func:`data_segments`) with only a
    small extent besides, which would fork once per trip over a few elements; ``None`` when a team shares it out. A
    data segment times a large extent (``0:notcnv`` bands of ``0:nnr`` grid points) is large work."""
    if small_count(count, facts) and not (one_per_thread(count) and large_body(state, entry, facts)):
        return SMALL_REASON.format(count=count)
    loop = innermost_loop(state, across_nested=True)
    if loop is None or short_loop(loop, facts):
        return None
    segments = data_segments(state, entry, facts.small)
    if not segments:
        return None
    sizes = entry.map.range.size()
    rest = count
    for dim in segments:
        rest = rest / sizes[dim]
    if not small_count(symbolic.simplify(rest), facts) or large_body(state, entry, facts):
        return None
    begin, end, step = entry.map.range[segments[0]]
    return DATA_SEGMENT_REASON.format(begin=begin, end=end)


def large_body(state: SDFGState, entry: nodes.MapEntry, facts: symbolic.Facts) -> bool:
    """Whether one iteration of ``entry`` is large work by itself: its body, nested SDFGs included, calls a library
    node (an FFT, a BLAS call) or runs a map whose iterations are not provably few. Then a handful of iterations is
    worth a fork after all (QE vexx's ``jblock`` map over a data segment of bands: four trips, each FFTs over the
    grid). A map whose exit reduces (WCR) is not: shared out, every iteration pays one synchronized update per
    element it folds (two atomics for a complex one)."""
    if any(edge.data.wcr is not None for edge in state.in_edges(state.exit_node(entry))):
        return False
    body = state.scope_subgraph(entry, include_entry=False, include_exit=False).nodes()
    inner = body + [m for n in body if isinstance(n, nodes.NestedSDFG) for m, owner in n.sdfg.all_nodes_recursive()]
    for node in inner:
        if isinstance(node, nodes.LibraryNode):
            return True
        if isinstance(node, nodes.MapEntry) and not small_count(node.map.range.num_elements(), facts):
            return True
    return nested_loop_work(state, entry, facts)


def nested_loop_work(state: SDFGState, entry: nodes.MapEntry, facts: symbolic.Facts) -> bool:
    """Whether a nested SDFG in ``entry``'s body runs a loop or a map whose trips are not provably few (cloudsc's
    level loops over ``klev``, velocity's edge maps over ``nproma`` in its level map's body): large work per
    iteration that :func:`pinned_inner_trips`, counting the maps of ``entry``'s own scope, does not see."""
    body = state.scope_subgraph(entry, include_entry=False, include_exit=False).nodes()
    nests = [nest for nest in body if isinstance(nest, nodes.NestedSDFG)]
    return any(
        isinstance(region, LoopRegion) and not short_loop(region, facts)
        for nest in nests
        for region in nest.sdfg.all_control_flow_regions(recursive=True)
    ) or any(
        isinstance(node, nodes.MapEntry) and not small_count(node.map.range.num_elements(), facts)
        for nest in nests
        for node, _ in nest.sdfg.all_nodes_recursive()
    )


def share_out_past_leading_segments(state: SDFGState, entry: nodes.MapEntry, facts: symbolic.Facts) -> None:
    """Collapse the leading data-segment axes of a parallel ``entry`` with its first larger one (an OpenMP
    ``collapse``), as for leading ``SMALL`` axes: the segment alone holds a handful of iterations to share out."""
    if collapsed_dimensions(entry.map) > 1 or innermost_loop(state, across_nested=True) is None:
        return
    segments = data_segments(state, entry, facts.small)
    lead = 0
    while lead in segments:
        lead += 1
    if lead == 0 or lead >= len(entry.map.params):
        return
    params = entry.map.params
    for dim in range(1, lead + 1):
        if {str(s) for s in subsets.Range([entry.map.range[dim]]).free_symbols} & set(params[:dim]):
            return  # a range that reads an earlier axis is no rectangle to collapse
    entry.map.schedule = entry.map.schedule.replace(collapse=lead + 1)


def at_most_one_trip(count: Any, facts_of: Callable[[], symbolic.Facts]) -> bool:
    """Whether a map of ``count`` iterations provably runs at most once: no loop at all, but a guard. ``facts_of``
    gives the facts at the map, asked only when the count's numeric bounds do not decide it."""
    if not symbolic.issymbolic(count):
        return count <= 1
    upper = symbolic.numeric_bounds(count)[1]
    if upper is not None and upper <= 1:
        return True
    at_most_one = symbolic.Relation(symbolic.RelationKind.LE, sympy.sympify(count), sympy.Integer(1))
    return symbolic.ask(at_most_one, facts_of()) is symbolic.Truth.TRUE


def few_trips(count: Any, facts_of: Callable[[], symbolic.Facts]) -> bool:
    """Whether a map of ``count`` iterations provably leaves threads of a team idle: a literal below the host's
    physical cores (at least ``SMALL_CONSTANT_EXTENT``), or a small count (:func:`small_count`)."""
    if not symbolic.issymbolic(count):
        return count < max(SMALL_CONSTANT_EXTENT, topology().physical_cores)
    return small_count(count, facts_of())


def wider(count: Any, outer: Any, facts_of: Callable[[], symbolic.Facts]) -> bool:
    """Whether a map of ``count`` iterations inside a map of ``outer`` gives a team more work to share out: not
    small, and more iterations than ``outer`` when both are literals."""
    if not symbolic.issymbolic(count):
        return count >= SMALL_CONSTANT_EXTENT and (symbolic.issymbolic(outer) or count > outer)
    return not small_count(count, facts_of())


def release_few_trips(
    state: SDFGState, wrapper: nodes.MapEntry, children: dict[Any, list[nodes.Node]], resolver: SymbolResolver
) -> list[tuple[SDFGState, nodes.MapEntry]] | None:
    """Make the unscheduled top-level map ``wrapper`` ``Sequential``, and hand the team to the maps directly in its body
    (or at the top of a nested SDFG there), when it runs at most one iteration, or fewer than a team has
    threads (:func:`few_trips`) or indexes ``SMALL`` dimensions only (:func:`~dace.transformation.helpers.small_map_axes`),
    and one of those maps shares out more (:func:`wider`). A body map whose scope reads a shared transient before
    writing it stays unscheduled, and so sequential (:func:`privatize_interior_transients`).

    :returns: the body maps to schedule, each with its state, or ``None`` when ``wrapper`` keeps the team.
    """
    count = wrapper.map.range.num_elements()
    facts_of = lambda: resolver.facts_at(state)
    one_trip = at_most_one_trip(count, facts_of)
    # A block map over ``start_blk:end_blk``, read from data, is as small as the block dimension it indexes
    if not one_trip and not few_trips(count, facts_of) and not all(small_map_axes(state, wrapper, resolver)):
        return None
    # Only unscheduled maps can take the team: one already ``Sequential`` (a split-off reduced axis) cannot
    body = body_maps(state, wrapper, children)
    if not one_trip and not any(wider(e.map.range.num_elements(), count, facts_of) for _, e in body):
        return None
    note_sequential(state, wrapper, ONE_TRIP_REASON if one_trip else FEW_TRIPS_REASON.format(count=count))
    return [
        (body_state, entry)
        for body_state, entry in body
        if privatize_interior_transients(body_state.sdfg, body_state, entry)
    ]


def nested_nodes(node: nodes.Node) -> list[nodes.Node]:
    """``node`` and, for a nested SDFG, every node inside it."""
    if not isinstance(node, nodes.NestedSDFG) or node.sdfg is None:
        return [node]
    return [node, *(inner for inner, _ in node.sdfg.all_nodes_recursive())]


def holds_library_nodes(state: SDFGState, wrapper: nodes.MapEntry) -> bool:
    """Whether the body of ``wrapper`` holds a library node, at any depth."""
    body = [node for child in state.scope_children()[wrapper] for node in nested_nodes(child)]
    return any(isinstance(node, nodes.LibraryNode) for node in body)


def body_maps(
    state: SDFGState, wrapper: nodes.MapEntry, children: dict[Any, list[nodes.Node]]
) -> list[tuple[SDFGState, nodes.MapEntry]]:
    """The unscheduled maps directly in the body of ``wrapper``, or at the top of a nested SDFG there, with their
    states."""
    maps = [(state, node) for node in children[wrapper] if unscheduled_map(node)]
    for nested in [n for n in children[wrapper] if isinstance(n, nodes.NestedSDFG) and n.sdfg is not None]:
        for inner in nested.sdfg.states():
            maps += [(inner, node) for node in inner.scope_children()[None] if unscheduled_map(node)]
    return maps


def folds_in_owning_maps(state: SDFGState, edge: MultiConnectorEdge, maps: list[nodes.MapEntry]) -> bool:
    """Whether every write behind ``edge``, an output of a map's body, is a fold that one of ``maps`` makes into
    elements its iterations own; ``edge`` leaves that map, or a nested SDFG whose states hold them."""
    if edge.data.wcr is None:
        return False
    if isinstance(edge.src, nodes.NestedSDFG):
        name = edge.src_conn
        writes = [
            (inner, write)
            for inner in edge.src.sdfg.states()
            for node in inner.data_nodes()
            if node.data == name and inner.entry_node(node) is None
            for write in inner.in_edges(node)
            if not write.data.is_empty()
        ]
    else:
        name, writes = edge.data.data, [(state, edge)]
    return bool(writes) and all(
        write.data.wcr is not None
        and isinstance(write.src, nodes.MapExit)
        and owner.entry_node(write.src) in maps
        and rows_owned(owner, owner.entry_node(write.src), name)
        for owner, write in writes
    )


def owning_body_maps(
    state: SDFGState, wrapper: nodes.MapEntry, children: dict[Any, list[nodes.Node]], resolver: SymbolResolver
) -> list[tuple[SDFGState, nodes.MapEntry]]:
    """The maps in the body of ``wrapper`` (:func:`body_maps`) when each of its outputs is a fold that one of them makes
    into elements its iterations own, no iteration of ``wrapper`` provably owns what it folds into, and each map is long
    enough for a team; else none. Shared out, ``wrapper`` needs atomics or a copy per thread: qe_cegterg's
    ``hpsi[:, ip * npwx:ip * npwx + npw]`` over ``ip < npol``, one or two spinor components."""
    maps = body_maps(state, wrapper, children)
    entries = [entry for _, entry in maps]
    ranges = dict(zip(wrapper.map.params, wrapper.map.range.ndrange(), strict=True))
    for edge in state.in_edges(state.exit_node(wrapper)):
        if edge.data.is_empty():
            continue
        if owned_by_iteration(edge.data.subset, wrapper.map.params, ranges, allow_slice=True):
            return []
        if not folds_in_owning_maps(state, edge, entries):
            return []
    if any(too_short_for_a_team(inner, entry, resolver.facts_at(inner)) for inner, entry in maps):
        return []
    return maps


def too_short_for_a_team(state: SDFGState, entry: nodes.MapEntry, facts: symbolic.Facts) -> bool:
    """Whether the map of ``entry`` has a small count (:func:`small_count`), or a literal one below the work that pays
    for a region: a symbolic count gets that test at run time (:func:`set_parallel_work_guard`)."""
    count = entry.map.range.num_elements()
    if small_count(count, facts):
        return True
    work = count * pinned_inner_trips(entry, state.scope_children())
    return (
        not symbolic.issymbolic(work)
        and work < libnode_parallelism.PARALLEL_MIN_WORK_PER_REGION
        and not nested_loop_work(state, entry, facts)
    )


def filled_bytes(state: SDFGState, entry: nodes.MapEntry, children: dict[Any, list[nodes.Node]]) -> Any:
    """The bytes an iteration of ``entry`` fills in transient arrays of a size neither literal nor ``SMALL``, directly
    in its body or in a nested SDFG there (qe_cegterg's grids per spinor component). One whose size only the nested SDFG
    or the iteration knows cannot be in a condition ahead of the map and does not count."""
    total = array_bytes(state.sdfg, {node.data for node in children[entry] if isinstance(node, nodes.AccessNode)})
    for nested in [n for n in children[entry] if isinstance(n, nodes.NestedSDFG) and n.sdfg is not None]:
        names = {node.data for inner in nested.sdfg.states() for node in inner.data_nodes()}
        for name in sorted(names):
            size = symbolic.pystr_to_symbolic(array_bytes(nested.sdfg, {name}))
            mapped = nested.symbol_mapping
            mapping = {s: symbolic.pystr_to_symbolic(mapped[s.name]) for s in size.free_symbols if s.name in mapped}
            if len(mapping) != len(size.free_symbols):
                continue
            size = size.subs(mapping, simultaneous=True)
            if not {s.name for s in size.free_symbols} & set(entry.map.params):
                total += size
    return total


def array_bytes(sdfg: SDFG, names: Collection[str]) -> Any:
    """The bytes of those of ``names`` that are transient arrays of a size neither literal nor ``SMALL``."""
    return sum(
        sdfg.arrays[name].total_size * sdfg.arrays[name].dtype.bytes
        for name in sorted(names)
        if sdfg.arrays[name].transient and type(sdfg.arrays[name]) is data.Array and problem_sized(sdfg, name)
    )


def fills_team(trips: Any, team: int, facts: symbolic.Facts) -> bool:
    """Whether ``trips`` is provably at least ``team``."""
    if not symbolic.issymbolic(trips):
        return trips >= team
    return symbolic.provably_le(sympy.Integer(team), sympy.sympify(trips), facts)


def scatters_unindexed(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Whether every write-conflict-resolved output of ``entry`` is a data-dependent scatter (a dynamic write) whose
    subset names none of its parameters (``rhoc[nl[k]]`` as ``rhoc[0:nnr]``): an OpenMP array ``reduction`` serves it
    under any ``collapse``, and it does not vectorize."""
    params = set(entry.map.params)
    wcr = [e for e in state.in_edges(state.exit_node(entry)) if not e.data.is_empty() and e.data.wcr is not None]
    return bool(wcr) and all(
        e.data.dynamic and not ({str(s) for s in e.data.subset.free_symbols} & params) for e in wcr
    )


def collapse_leading_axes(state: SDFGState, entry: nodes.MapEntry, resolver: SymbolResolver) -> bool:
    """Share out the leading axes of a parallel map together (an OpenMP ``collapse``) until their iterations provably
    fill ``ITERATIONS_PER_THREAD`` per core: an elementwise map over ``(nblocks, 1024, k)`` shares out ``nblocks``
    alone otherwise. In a map that writes no write-conflict-resolved output, the innermost (contiguous) axis never
    joins the collapse: it moves into an inner ``Sequential`` map, which ``MarkSIMDMaps`` vectorizes, unless the body
    runs a long loop of its own (:func:`nested_loop_work`), which does not vectorize. Of the maps that
    reduce, only a data-dependent scatter into an output no axis indexes (:func:`scatters_unindexed`) is collapsed,
    over every axis it needs, the innermost included: it does not vectorize, and ``addusxx_g``'s scatter over
    ``(ntyp, nat, ngms)`` would otherwise share out its one or two species alone. An axis whose range reads an earlier
    one ends the collapse.

    :returns: whether ``entry`` was collapsed.
    """
    params, ranges = entry.map.params, entry.map.range
    # Its outputs, not its body: a sum into an iteration's own scalar (newdxx_g's sum over G per pair) conflicts with
    # no other iteration
    reduces = any(edge.data.wcr is not None for edge in state.in_edges(state.exit_node(entry)))
    if reduces and not scatters_unindexed(state, entry):
        return False
    team, facts = ITERATIONS_PER_THREAD * topology().physical_cores, resolver.facts_at(state, entry)
    # A body that runs a long loop of its own does not vectorize, so its innermost axis joins too (newdxx_g's folded
    # pair map over 19 x 19 projector pairs, each a sum over the G vectors)
    whole = reduces or nested_loop_work(state, entry, facts)
    if collapsed_dimensions(entry.map) > 1 or len(params) < (2 if whole else 3):
        return False
    sizes, depth = ranges.size(), 1
    trips = sizes[0]
    last = len(params) if whole else len(params) - 1
    while depth < last and not fills_team(trips, team, facts):
        if set(subsets.Range([ranges[depth]]).free_symbols) & set(params[:depth]):
            break
        trips, depth = trips * sizes[depth], depth + 1
    if depth == 1:
        return False
    if depth < len(params):
        MapExpansion.apply_to(
            state.sdfg,
            map_entry=entry,
            options={"inner_schedule": dtypes.ScheduleType.Sequential, "split_at": depth},
            save=False,
        )
    entry.map.schedule = entry.map.schedule.replace(collapse=depth)
    return True


def unscheduled_map(node: nodes.Node) -> bool:
    """Whether ``node`` is a map entry whose schedule is not decided yet (``Default``)."""
    return isinstance(node, nodes.MapEntry) and node.map.schedule == dtypes.ScheduleType.Default


def collapse_onto_injective_scatter(state: SDFGState, entry: nodes.MapEntry) -> nodes.MapEntry:
    """Merge the maps perfectly nested in ``entry`` into it when a dynamic write-conflict-resolved output of the nest
    is distinct along an inner map's axis only (:func:`injective_scatter_params` over the whole nest): rule 2 can then
    share that axis out and walk the outer ones inside, without atomics. QE ``addusxx_g``'s nest over ``(nt, na, ig)``
    scatters ``rhoc[nl[ig]]``: before the merge, ``(nt, na)`` reduced into the whole of ``rhoc``.

    :returns: the merged map entry, or ``entry`` unchanged.
    """
    chain = [entry]
    while True:
        inner = [n for n in state.scope_children()[chain[-1]] if isinstance(n, nodes.MapEntry)]
        axes = {p for e in chain for p in e.map.params}
        # The merged map is a rectangle: no inner range may read an axis of the chain
        if len(inner) != 1 or {str(s) for s in inner[0].map.range.free_symbols} & axes:
            break
        if not MapCollapse.can_be_applied_to(state.sdfg, outer_map_entry=chain[-1], inner_map_entry=inner[0]):
            break
        chain.append(inner[0])
    if len(chain) < 2:
        return entry
    nested = {p for e in chain[1:] for p in e.map.params}
    edges = [
        e
        for e in state.in_edges(state.exit_node(entry))
        if not e.data.is_empty() and e.data.wcr is not None and e.data.dynamic
    ]
    if not edges or not all(injective_scatter_params(state, entry, e, chain) & nested for e in edges):
        return entry
    for inner_entry in chain[1:]:
        entry, _ = MapCollapse.apply_to(state.sdfg, outer_map_entry=entry, inner_map_entry=inner_entry, save=False)
    return entry


def mark_owned_folds_nonatomic(state: SDFGState, entry: nodes.MapEntry) -> None:
    """Marks non-atomic the folds inside the parallel map ``entry`` into outputs each iteration owns
    (:func:`owned_by_iteration`): kmeans' ``x_sqnorm[i] += X[i, j] ** 2`` walks ``j`` inside the map over ``i`` on one
    thread, so no other thread updates ``x_sqnorm[i]``. :func:`reduction_output_params` splits nothing off such a
    map, as no axis is reduced."""
    exit_node = state.exit_node(entry)
    owned = [
        edge
        for edge in state.in_edges(exit_node)
        if not edge.data.is_empty()
        and edge.data.wcr is not None
        and owned_by_iteration(
            edge.data.get_dst_subset(edge, state),
            entry.map.params,
            dict(zip(entry.map.params, entry.map.range.ndrange())),
        )
        and not writes_meet(state, entry, edge.data.data, set(entry.map.params))
    ]
    names = {edge.data.data for edge in owned}
    if not names:
        return
    for edge in state.out_edges(exit_node):
        if edge.data.wcr is not None and edge.data.data in names:
            edge.data.wcr_nonatomic = True
    for edge in state.scope_subgraph(entry, include_entry=False, include_exit=False).edges():
        if edge.data.wcr is not None and edge.data.data in names:
            edge.data.wcr_nonatomic = True
    scatters = [(state.memlet_path(edge)[0].src, state.memlet_path(edge)[0].src_conn, edge.data.data) for edge in owned]
    mark_nonatomic(state, entry, [s for s in scatters if isinstance(s[0], nodes.NestedSDFG)])
    for edge in owned:
        edge.data.wcr_nonatomic = True


def mark_segment_folds_nonatomic(state: SDFGState, entry: nodes.MapEntry) -> None:
    """Marks non-atomic the folds a nested body of the parallel map ``entry`` makes, at any depth, into a container
    every iteration of ``entry`` owns its part of (:func:`~dace.transformation.dataflow.wcr_conversion.
    outer_maps_vary_index`: HSTU attention's ``out[offsets[b] + i, h, :] +=`` inside a map over ``b``, ``offsets``
    nondecreasing). Every fold of the container must be proven, through maps that each fold alone walks in order
    (``Sequential``) or that own their elements too; a body may still update it in many places, at one position along
    ``entry``'s parameters (:func:`one_position`): ``a[j]`` beside ``a[j + 1]`` meet across iterations."""
    params = set(entry.map.params)
    for body in state.scope_children()[entry]:
        if not isinstance(body, nodes.NestedSDFG):
            continue
        folds: dict[str, list] = {}
        proven: dict[str, bool] = {}
        written: dict[str, list[subsets.Subset]] = {}
        for inner in body.sdfg.all_sdfgs_recursive():
            for inner_state in inner.states():
                for edge in inner_state.edges():
                    name = edge.data.data
                    if edge.data.wcr is None or name not in body.sdfg.arrays or inner.arrays[name].transient:
                        continue
                    folds.setdefault(name, []).append(edge)
                    if isinstance(edge.src, (nodes.MapExit, nodes.NestedSDFG)):
                        continue
                    proven[name] = proven.get(name, True) and fold_owned(inner, inner_state, edge, params)
                    written.setdefault(name, []).append(in_names_of(body.sdfg, inner, edge.data.subset))
        for name, edges in folds.items():
            if proven.get(name, False) and (
                len({str(subset) for subset in written[name]}) == 1 or one_position(written[name], params)
            ):
                for edge in edges:
                    edge.data.wcr_nonatomic = True


def in_names_of(outer: SDFG, sdfg: SDFG, subset: subsets.Subset) -> subsets.Subset:
    """``subset`` of ``sdfg``, nested in ``outer``, in the names of ``outer``. A symbol that no mapping passes in gets
    a name of its SDFG: two bodies may both call a symbol of their own ``k``."""
    while sdfg is not outer:
        mapping = sdfg.parent_nsdfg_node.symbol_mapping
        memlet = Memlet(data="renamed", subset=copy.deepcopy(subset))
        memlet.replace({str(s): mapping.get(str(s), f"{s}__{sdfg.cfg_id}") for s in subset.free_symbols})
        subset, sdfg = memlet.subset, sdfg.parent_sdfg
    return subset


def fold_owned(sdfg: SDFG, state: SDFGState, edge, params: set[str]) -> bool:
    """Whether the fold ``edge`` writes an element only the iteration of ``params`` it runs in writes, every map
    between them walking it in order or owning its element too."""
    owners = set(params)
    for scope in get_parent_map_and_loop_scopes(sdfg, edge.src, state):
        if not isinstance(scope, nodes.MapEntry) or params & set(scope.map.params):
            continue
        if scope.map.schedule != dtypes.ScheduleType.Sequential:
            owners |= set(scope.map.params)
    ranges = enclosing_map_ranges(sdfg, state, edge.src)
    inner = [p for p, unused, unused2 in ranges if p not in owners]
    return outer_maps_vary_index(sdfg, edge.data.subset, edge.data.data, owners, inner, ranges)


def small_indexing_axes(state: SDFGState, entry: nodes.MapEntry, indexing: set[str]) -> bool:
    """Whether every axis indexing ``entry``'s reduced outputs is SMALL and some reduced axis is not: sharing the
    indexing axes out would leave the threads idle."""
    facts = SymbolResolver().facts_at(state, entry)
    small = {p: symbolic.is_small_extent(size, facts) for p, size in zip(entry.map.params, entry.map.range.size())}
    return all(small[p] for p in indexing) and any(not small[p] for p in small if p not in indexing)


def share_out_indexing_axes(state: SDFGState, entry: nodes.MapEntry, indexing: set[str]) -> nodes.MapEntry:
    """Move the ``indexing`` axes of ``entry`` to the front and split the reduced ones off into an inner
    ``Sequential`` map: ``entry`` keeps the indexing axes, collapsed, unless one of them is contiguous
    (:func:`stripe_inside_reduced_axes`). Inverted when those axes are SMALL
    (:func:`small_indexing_axes`): ``entry`` becomes a ``Sequential`` loop over them around a ``CPU_Multicore`` map
    over the reduced axes (module docstring, rule 2).

    :returns: the map entry sharing out the indexing axes.
    """
    inverted = small_indexing_axes(state, entry, indexing)
    distinct = [] if inverted else injective_scatters(state, entry, indexing)
    block = stripe_block(state, entry, indexing)
    if block:
        return stripe_inside_reduced_axes(state, entry, indexing, block)
    if inverted:
        order = [p for p in entry.map.params if p in indexing] + [p for p in entry.map.params if p not in indexing]
        if order != entry.map.params:
            MapDimShuffle.apply_to(state.sdfg, map_entry=entry, options={"parameters": order}, save=False)
        MapExpansion.apply_to(
            state.sdfg,
            map_entry=entry,
            options={"inner_schedule": dtypes.ScheduleType.Sequential, "expansion_limit": len(indexing)},
            save=False,
        )
        inner = entry
        for _ in indexing:
            inner.map.schedule = dtypes.ScheduleType.Sequential
            inner = next(e.dst for e in state.out_edges(inner) if isinstance(e.dst, nodes.MapEntry))
        inner.map.schedule = dtypes.ScheduleType.CPU_Multicore
        return entry
    split_off_reduced_axes(state, entry, indexing, distinct)
    entry.map.schedule = dtypes.ScheduleType.CPU_Multicore
    entry.map.schedule = entry.map.schedule.replace(collapse=len(indexing))
    return entry


def stripe_block(state: SDFGState, entry: nodes.MapEntry, indexing: set[str]) -> list[str]:
    """The indexing axes :func:`share_out_indexing_axes` walks inside the reduced ones, the last one cut into stripes,
    or none for another split: not when the indexing axes are SMALL (inverted) or an injective scatter keeps the plain
    split, which writes it without atomics (``mark_nonatomic``). None without the thread count of the top-level SDFG,
    which sizes the stripes."""
    if small_indexing_axes(state, entry, indexing) or injective_scatters(state, entry, indexing):
        return []
    # Ingestion declares the thread count, and pruning drops it again while nothing reads it; a nested SDFG would
    # need it mapped in
    if state.sdfg.parent_sdfg is None:
        SupplyNumThreads().apply_pass(state.sdfg, {})
    if symbolic.NUM_THREADS_SYMBOL not in state.sdfg.symbols:
        return []
    return contiguous_indexing_axes(state, entry, entry.map.params, indexing)


def copies_pay(state: SDFGState, entry: nodes.MapEntry, indexing: set[str]) -> bool:
    """Whether sharing out ``entry``'s reduced axes with a copy of the output per thread is a version worth having
    beside the stripes: a reduced axis is not SMALL (else the indexing axes are the long ones), and no fold comes
    from a nested SDFG (a guarded fold there would take atomics; an array reduction privatizes the others)."""
    facts = SymbolResolver().facts_at(state, entry)
    sizes = dict(zip(entry.map.params, entry.map.range.size(), strict=True))
    if all(symbolic.is_small_extent(sizes[p], facts) for p in entry.map.params if p not in indexing):
        return False
    folds = [e for e in state.scope_subgraph(entry).edges() if e.data.wcr is not None]
    return not any(isinstance(state.memlet_path(e)[0].src, nodes.NestedSDFG) for e in folds)


def stripe_tile(state: SDFGState, entry: nodes.MapEntry, shared: list[str], block: list[str]) -> Any:
    """The stripe width :func:`stripe_inside_reduced_axes` cuts the last axis of ``block`` into: the strip-mined tile of
    :func:`~dace.transformation.passes.cpu_specialization.strip_mine_interchange.tile_size`. The ``shared``
    axes are shared out with the stripes, so that axis serves only the threads they leave idle: cut for the whole team,
    a stencil's rows of 96 became eight strips, each of them a walk over the whole grid.

    With a second axis in ``block``, each step of the reduced axes walks a plane, and a narrower stripe starts more and
    shorter rows in it without a reuse of the cache. The stripe is then one share per idle thread, the whole row if
    there is none (conv_3d with rows of 287, 1 thread: 1716 ms in stripes of 144, 1245 ms whole)."""
    from dace.transformation.passes.cpu_specialization.strip_mine_interchange import THREADS_SYMBOL, Cut, tile_size

    axis = block[-1]
    body = state.scope_subgraph(entry)
    per_position = sum(
        state.sdfg.arrays[e.data.data].dtype.bytes
        for e in body.edges()
        if not e.data.is_empty() and axis in {str(s) for s in e.data.subset.free_symbols}
    )
    sizes = dict(zip(entry.map.params, entry.map.range.size(), strict=True))
    team = symbolic.int_ceil(THREADS_SYMBOL, sympy.Mul(*(sizes[p] for p in shared)))
    return tile_size(Cut([], sizes[axis], True, per_position), team, one_per_thread=len(block) > 1)


def share_out_reduced_axes(state: SDFGState, entry: nodes.MapEntry, indexing: set[str]) -> nodes.MapEntry:
    """Share out ``entry``'s reduced axes and walk the indexing ones in an inner ``Sequential`` map: each thread folds
    into its own copy of the output (an array reduction), as a nest with the reduced axis outside runs.

    :returns: the map entry sharing out the reduced axes.
    """
    reduced = [p for p in entry.map.params if p not in indexing]
    order = reduced + [p for p in entry.map.params if p in indexing]
    if order != entry.map.params:
        MapDimShuffle.apply_to(state.sdfg, map_entry=entry, options={"parameters": order}, save=False)
    MapExpansion.apply_to(
        state.sdfg,
        map_entry=entry,
        options={"inner_schedule": dtypes.ScheduleType.Sequential, "split_at": len(reduced)},
        save=False,
    )
    entry.map.schedule = dtypes.ScheduleType.CPU_Multicore
    entry.map.schedule = entry.map.schedule.replace(collapse=len(reduced))
    return entry


def contiguous_indexing_axes(
    state: SDFGState, body: nodes.MapEntry, params: list[str], indexing: set[str]
) -> list[str]:
    """The axes a fold runs inside its reduced ones, innermost last, all of ``indexing``, the axes among ``params`` its
    output is indexed by. The innermost is the one along which fewer accesses move by more than one element
    (:func:`~dace.transformation.passes.minimize_access_strides.strided_accesses`) than along every reduced axis. None
    otherwise: the register sum over a reduced axis is as contiguous and needs no stripes. ``body`` is the innermost
    map of the fold, ``params`` all its axes.

    A reduced axis may also move a read to another row, as in a stencil's sum over its neighbours. A register sum then
    opens all those rows for every element, so the output's axis wins a tie. The next indexing axis joins it if an
    indexing axis is left to share out: each step of the innermost axis alone opens every such row anew, where a walk
    over both axes streams along them (vector_stencil_4d with rows of 8, 1 thread: 165 to 69 ms)."""
    edges = state.scope_subgraph(body, include_entry=True, include_exit=True).edges()
    accesses = [(desc, begins) for desc, unused, begins in access_begins(edges, state.sdfg)]
    # A fold out of an access node names that node, not the output
    for edge in state.in_edges(state.exit_node(body)):
        target = state.memlet_path(edge)[-1].dst
        if not edge.data.is_empty() and isinstance(target, nodes.AccessNode) and target.data != edge.data.data:
            desc, subset = state.sdfg.arrays[target.data], edge.data.get_dst_subset(edge, state)
            if isinstance(desc, data.Array) and subset is not None:
                accesses.append((desc, [begin for begin, unused, unused2 in subset.ndrange()]))
    strided = strided_accesses(accesses, params)
    fewest = min(strided.values())
    owners = [p for p in params if p in indexing and strided[p] == fewest]
    if not owners:
        return []
    axis = owners[-1]
    others = [p for p in params if p in indexing and p != axis]
    reduced = [p for p in params if p not in indexing]
    moved = any(
        any(strided_accesses([access], reduced).values())
        for access in accesses
        if any(axis in {str(s) for s in as_basic(index).free_symbols} for index in access[1])
    )
    if not moved and any(strided[p] == fewest for p in reduced):
        return []
    return [others[-1], axis] if moved and len(others) > 1 else [axis]


def stripe_seed(state: SDFGState, entry: nodes.MapEntry, indexing: set[str]) -> nodes.MapEntry | None:
    """The map that fills the elements the fold at ``entry`` adds into and can run in the fold's stripes: ordered just
    before it, over its ``indexing`` axes, each iteration writing exactly the elements the fold's same iteration of
    those axes folds into, and no other iteration's. Neither reads what the other writes, so the fill of one stripe may
    wait until the stripe is summed. ``None`` if there is no such map."""
    before = [e.src for e in state.in_edges(entry) if e.data.is_empty() and isinstance(e.src, nodes.MapExit)]
    if len(before) != 1:
        return None
    seed_exit = before[0]
    seed = state.entry_node(seed_exit)
    ranges = dict(zip(entry.map.params, entry.map.range.ndrange()))
    if state.entry_node(seed) is not None or seed.map.schedule not in CPU_PARALLEL_SCHEDULES:
        return None
    if dict(zip(seed.map.params, seed.map.range.ndrange())) != {p: ranges[p] for p in indexing}:
        return None
    if any(
        e.dst is not entry and not (isinstance(e.dst, nodes.AccessNode) and state.out_degree(e.dst) == 0)
        for e in state.out_edges(seed_exit)
    ):
        return None
    body = state.scope_subgraph(seed, include_entry=False, include_exit=False)
    if any(not isinstance(n, (nodes.Tasklet, nodes.AccessNode)) for n in body.nodes()):
        return None
    fills: dict[str, subsets.Subset] = {}
    for edge in state.in_edges(seed_exit):
        if edge.data.is_empty():
            continue
        name = state.memlet_path(edge)[-1].dst.data
        subset = edge.data.get_dst_subset(edge, state)
        if edge.data.wcr is not None or subset is None or fills.setdefault(name, subset) != subset:
            return None
        if not owned_by_iteration(subset, sorted(indexing), ranges):
            return None
    folded: set[str] = set()
    for edge in state.in_edges(state.exit_node(entry)):
        if edge.data.is_empty():
            continue
        name = state.memlet_path(edge)[-1].dst.data
        folded.add(name)
        if name in fills and (edge.data.wcr is None or edge.data.get_dst_subset(edge, state) != fills[name]):
            return None
    fold_reads = {state.memlet_path(e)[0].src.data for e in state.in_edges(entry) if not e.data.is_empty()}
    fold_reads |= {n.data for n in state.scope_subgraph(entry).nodes() if isinstance(n, nodes.AccessNode)}
    if not fills or not set(fills) <= folded or fold_reads & set(fills):
        return None
    for edge in state.out_edges(seed):
        if edge.data.is_empty():
            continue
        name = state.memlet_path(edge)[0].src.data
        if name in folded and edge.data.get_src_subset(edge, state) != fills.get(name):
            return None
    touched = fold_reads | folded | {state.memlet_path(e)[0].src.data for e in state.in_edges(seed) if e.data.data}
    if any(isinstance(state.sdfg.arrays[name], (data.View, data.Reference)) for name in touched):
        return None
    return seed


def stripe_axes(
    state: SDFGState, entry: nodes.MapEntry, indexing: set[str], block: list[str], width: str
) -> tuple[nodes.MapEntry, nodes.MapEntry]:
    """Cut the last axis of ``block`` of the map ``entry`` into stripes of ``width``, shared out with the ``indexing``
    axes outside ``block``; the other axes, then ``block``, run in an inner ``Sequential`` map.

    :returns: the map entries of the stripes and of the inner map.
    """
    sdfg, params, schedule, axis = state.sdfg, entry.map.params, entry.map.schedule, block[-1]
    shared = [p for p in params if p in indexing and p not in block]
    StripMining.apply_to(
        sdfg,
        map_entry=entry,
        options={"dim_idx": params.index(axis), "tile_size": symbolic.pystr_to_symbolic(width)},
        save=False,
    )
    stripes = state.entry_node(entry)
    order = shared + [p for p in entry.map.params if p not in indexing] + block
    MapDimShuffle.apply_to(sdfg, map_entry=entry, options={"parameters": order}, save=False)
    inner = entry
    if shared:
        MapExpansion.apply_to(
            sdfg,
            map_entry=entry,
            options={"inner_schedule": dtypes.ScheduleType.Sequential, "split_at": len(shared)},
            save=False,
        )
        inner = next(e.dst for e in state.out_edges(entry) if isinstance(e.dst, nodes.MapEntry))
        # The strip-mined map is the tile loop (``Sequential``), the stripes map unscheduled: both take ``schedule``
        # below, and MapCollapse joins only equal schedules
        entry.map.schedule = stripes.map.schedule
        stripes, _ = MapCollapse.apply_to(sdfg, outer_map_entry=stripes, inner_map_entry=entry, save=False)
    stripes.map.schedule = (
        schedule if schedule == dtypes.ScheduleType.CPU_Multicore else dtypes.ScheduleType.CPU_Multicore
    )
    stripes.map.schedule = stripes.map.schedule.replace(collapse=len(shared) + 1)
    inner.map.schedule = dtypes.ScheduleType.Sequential
    return stripes, inner


def move_into_stripes(state: SDFGState, seed: nodes.MapEntry, stripes: nodes.MapEntry, inner: nodes.MapEntry) -> None:
    """Move the body of the map ``seed`` into the map ``stripes`` of the same iterations, ahead of its map ``inner``."""
    seed_exit, stripes_exit = state.exit_node(seed), state.exit_node(stripes)
    connectors: dict[str | None, str | None] = {None: None}
    for edge in list(state.in_edges(seed)):
        connector = None
        if edge.dst_conn is not None:
            connector = stripes.next_connector(edge.dst_conn[3:])
            stripes.add_in_connector("IN_" + connector)
            stripes.add_out_connector("OUT_" + connector)
            connectors["OUT_" + edge.dst_conn[3:]] = "OUT_" + connector
            connector = "IN_" + connector
        state.add_edge(edge.src, edge.src_conn, stripes, connector, edge.data)
        state.remove_edge(edge)
    for edge in list(state.out_edges(seed)):
        state.add_edge(stripes, connectors[edge.src_conn], edge.dst, edge.dst_conn, edge.data)
        state.remove_edge(edge)
    # What the seed wrote leaves the stripes as before, through a node the fold's map is ordered after
    filled: dict[str, nodes.AccessNode] = {}
    for edge in list(state.out_edges(seed_exit)):
        if edge.data.is_empty():
            state.remove_edge(edge)
            continue
        connector = edge.src_conn[4:]
        (write,) = state.in_edges_by_connector(seed_exit, "IN_" + connector)
        name = edge.dst.data
        if name not in filled:
            filled[name] = state.add_access(name)
            state.add_nedge(filled[name], inner, Memlet())
        state.add_edge(write.src, write.src_conn, filled[name], None, write.data)
        out = stripes_exit.next_connector(name)
        stripes_exit.add_in_connector("IN_" + out)
        stripes_exit.add_out_connector("OUT_" + out)
        state.add_edge(filled[name], None, stripes_exit, "IN_" + out, copy.deepcopy(write.data))
        state.add_edge(stripes_exit, "OUT_" + out, edge.dst, None, edge.data)
        state.remove_edge(write)
        state.remove_edge(edge)
    for edge in state.in_edges(seed_exit):
        state.add_edge(edge.src, edge.src_conn, stripes_exit, None, edge.data)
    state.remove_node(seed)
    state.remove_node(seed_exit)


def stripe_inside_reduced_axes(
    state: SDFGState, entry: nodes.MapEntry, indexing: set[str], block: list[str]
) -> nodes.MapEntry:
    """Share ``entry``'s indexing axes outside ``block`` out with the last axis of ``block`` cut into stripes (the
    strip-mined tile of :func:`~dace.transformation.passes.cpu_specialization.strip_mine_interchange.tile_size`), and
    walk the reduced axes, then ``block``, in an inner ``Sequential`` map: every write stays in the one iteration
    owning its stripe, and the innermost loop runs along the contiguous axis. A map filling what the fold adds into
    (:func:`stripe_seed`) runs in the same stripes, each filling its elements right before it sums into them: apart,
    the fill writes the whole output and the fold reads it back from memory.

    :returns: the map entry sharing out the stripes and the other indexing axes.
    """
    sdfg, params, axis = state.sdfg, entry.map.params, block[-1]
    shared = [p for p in params if p in indexing and p not in block]
    ranges = dict(zip(params, entry.map.range.ndrange()))
    seed = stripe_seed(state, entry, indexing)
    # Computed once, before the map: written out in the bound of the innermost loop, the divisions of the width run on
    # every iteration (conv_3d, 1 thread: 284 to 7585 ms when the width became longer)
    width = sdfg.find_new_symbol(f"{axis}_stripe_width")
    sdfg.add_symbol(width, sdfg.symbols[symbolic.NUM_THREADS_SYMBOL])
    region = state.parent_graph
    region.add_state_before(
        state,
        f"{state.label}_stripe_width",
        is_start_block=region.start_block is state,
        assignments={width: symbolic.symstr(stripe_tile(state, entry, shared, block))},
    )
    stripes, inner = stripe_axes(state, entry, indexing, block, width)
    # The stripes cut ``axis`` into disjoint ranges, so a fold into an element the indexing axes name has one writer
    owned = [
        edge
        for edge in state.scope_subgraph(stripes, include_entry=False, include_exit=False).edges()
        if edge.data.wcr is not None
        and owned_by_iteration(edge.data.get_dst_subset(edge, state), sorted(indexing), ranges)
    ]
    names = {edge.data.data for edge in owned}
    for edge in owned + state.out_edges(state.exit_node(stripes)):
        if edge.data.wcr is not None and edge.data.data in names:
            edge.data.wcr_nonatomic = True
    # A guarded fold writes from inside a nested SDFG (ICON graupel's species sum): its inner writes have one writer too
    sources = [(state.memlet_path(edge)[0], edge.data.data) for edge in owned]
    mark_nonatomic(
        state, stripes, [(e.src, e.src_conn, name) for e, name in sources if isinstance(e.src, nodes.NestedSDFG)]
    )
    if seed is not None:
        filling, unused = stripe_axes(state, seed, set(seed.map.params), block, width)
        move_into_stripes(state, filling, stripes, inner)
        propagation.propagate_memlets_state(sdfg, state)
    return stripes


def version_map(
    state: SDFGState,
    entry: nodes.MapEntry,
    condition: str,
    label: str,
    first: str,
    second: str,
    seed: nodes.MapEntry | None = None,
) -> tuple[ControlFlowRegion, ControlFlowRegion]:
    """Move the map ``entry``, with the map ``seed`` before it, into a nested SDFG whose one state becomes two copies of it, the first run where
    ``condition``, over the thread count, holds; ``label`` ends the name of the conditional.

    :returns: the regions of the two copies, labeled ``first`` and ``second``.
    """
    sdfg = state.sdfg
    moved = state.scope_subgraph(entry).nodes()
    if seed is not None:
        moved = state.scope_subgraph(seed).nodes() + moved
    nested = nest_state_subgraph(sdfg, state, SubgraphView(state, moved), name=f"{entry.map.label}_versions")
    inner = nested.sdfg
    if symbolic.NUM_THREADS_SYMBOL not in inner.symbols:
        inner.add_symbol(symbolic.NUM_THREADS_SYMBOL, sdfg.symbols[symbolic.NUM_THREADS_SYMBOL])
    nested.symbol_mapping[symbolic.NUM_THREADS_SYMBOL] = symbolic.pystr_to_symbolic(symbolic.NUM_THREADS_SYMBOL)
    body = inner.start_block
    conditional, first_region, second_region = version_block(
        body,
        f"{entry.map.label}_{label}",
        (condition, copy.deepcopy(body), first),
        (None, copy.deepcopy(body), second),
    )
    # The versions are exclusive, but a pass reading per-state transients would see one
    # name in two states, so the copied version gets its own transients
    local = [name for name, desc in inner.arrays.items() if desc.transient]
    renamed = {
        name: inner.add_datadesc(f"{name}_copies", copy.deepcopy(inner.arrays[name]), find_new_name=True)
        for name in local
    }
    second_region.start_block.replace_dict(renamed)
    return first_region, second_region


@properties.make_properties
class DecideCpuParallelAxes(ppl.Pass):
    """Decide the schedule of every CPU map and the axes a parallel one shares out (module docstring)."""

    CATEGORY: str = "Device Specialization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Scopes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> set[type[ppl.Pass] | ppl.Pass]:
        return set()

    def apply_pass(self, sdfg: SDFG, _pipeline_results: dict[str, Any]) -> int | None:
        """Decide every CPU map's schedule top-down, then share out leading ``SMALL`` axes.

        :param sdfg: the SDFG to specialize, in place, with its maps' schedules not yet inferred.
        :param _pipeline_results: unused.
        :returns: how many maps were released, split, pinned or collapsed, or ``None`` if none were.
        """
        self.pinned = 0
        self.resolver = SymbolResolver()
        # One pass's worth of enclosing-loop trip-count verdicts: this pass never mutates a
        # LoopRegion's bounds, so a verdict computed under one scope stays valid for a sibling
        # transfer under the same loop.
        self.loop_cache: dict[int, bool] = {}
        self.varying_cache: dict[int, set[str]] = {}
        # The maps that gave up the team with library nodes in their body, each with its SDFG
        self.in_order: list[tuple[SDFG, nodes.MapEntry]] = []
        self.visit_region(sdfg, False, None)
        # A library node expands to sequential maps under any map, to a team's under a loop. The inner ones first: a
        # loop around them moves them to another SDFG. After the walk, which holds the states a loop splits.
        for owner, entry in reversed(self.in_order):
            helpers.map_to_loops(owner, entry)
        candidates = [
            (node, state)
            for node, state in sdfg.all_nodes_recursive()
            if isinstance(node, nodes.MapEntry) and node.map.schedule == dtypes.ScheduleType.CPU_Multicore
        ]
        resolver = SymbolResolver()
        split = sum(
            share_out_past_leading_small_axes(state, entry, resolver) is not None for entry, state in candidates
        )
        parallel = [
            (node, state)
            for node, state in sdfg.all_nodes_recursive()
            if isinstance(node, nodes.MapEntry) and node.map.schedule == dtypes.ScheduleType.CPU_Multicore
        ]
        split += sum(collapse_leading_axes(state, entry, resolver) for entry, state in parallel)
        # Once every schedule is final, so the maps a fold walks in order are known
        for node, state in sdfg.all_nodes_recursive():
            if isinstance(node, nodes.MapEntry) and node.map.schedule == dtypes.ScheduleType.CPU_Multicore:
                mark_segment_folds_nonatomic(state, node)
        return (self.pinned + split) or None

    def visit_region(self, region: ControlFlowRegion, in_parallel: bool, enclosing: dtypes.ScheduleType | None) -> None:
        """Walk ``region``'s blocks, threading whether a parallel map encloses them.

        :param region: the control-flow region (or nested SDFG) to walk.
        :param in_parallel: whether a device-parallel map encloses this region.
        :param enclosing: the schedule of the innermost map enclosing this region, or ``None``.
        """
        for block in region.nodes():
            if isinstance(block, SDFGState):
                self.visit_scope(block, block.scope_children(), None, in_parallel, enclosing)
            elif isinstance(block, ConditionalBlock):
                # A ConditionalBlock is NOT a ControlFlowRegion, so its branches are only reachable
                # through ``branches``. Everything an ``if`` guards was invisible here otherwise --
                # amg_setup puts its whole body under one, and every map inside it kept a region it
                # could not pay for.
                for _condition, branch in block.branches:
                    self.visit_region(branch, in_parallel, enclosing)
            elif isinstance(block, ControlFlowRegion):
                self.visit_region(block, in_parallel, enclosing)

    def visit_scope(
        self,
        state: SDFGState,
        children: dict[Any, list[nodes.Node]],
        entry: nodes.MapEntry | None,
        in_parallel: bool,
        enclosing: dtypes.ScheduleType | None,
    ) -> None:
        """Decide the nodes directly inside one scope, then descend into their scopes.

        :param state: the state holding the scope.
        :param children: ``state.scope_children()``, built once per state and again after a map is split.
        :param entry: the scope's map entry, or ``None`` for the state's top level.
        :param in_parallel: whether a device-parallel map encloses this scope.
        :param enclosing: the schedule of the innermost map enclosing this scope, or ``None``.
        """
        for node in list(children[entry]):
            # A map the fold after it took into its stripes is gone
            if node not in children[entry]:
                continue
            if isinstance(node, nodes.MapEntry):
                body_in_parallel, reshaped, node = self.decide_map(state, node, in_parallel, enclosing, children)
                if reshaped:
                    children = state.scope_children()
                if node is None:  # versioned: each version's body is decided already
                    continue
                # A map left to schedule inference leaves its body to it too
                inner = enclosing if node.map.schedule == dtypes.ScheduleType.Default else node.map.schedule
                self.visit_scope(state, children, node, body_in_parallel, inner)
            elif isinstance(node, nodes.LibraryNode):
                # A node whose work per entry is the chunk an enclosing loop hands it (FindFirst) opts out of
                # the loop half of the re-entry rule; an enclosing parallel map still serializes it.
                loop_reentry = serial_on_loop_reentry(node)
                if node.schedule in CPU_PARALLEL_SCHEDULES and (
                    in_parallel or (loop_reentry and self.loop_serializes(state, node))
                ):
                    node.schedule = dtypes.ScheduleType.Sequential
                    self.pinned += 1
            elif isinstance(node, nodes.NestedSDFG) and node.sdfg is not None:
                self.visit_region(node.sdfg, in_parallel, enclosing)

    def version_stripes(self, state: SDFGState, entry: nodes.MapEntry, indexing: set[str], block: list[str]) -> None:
        """Version the fold at ``entry`` on the stripe count: stripes of ``block``, times the indexing axes they
        collapse with, give every thread work only when they are many (s176's ``a[i]``), and a short axis alone
        (kmeans' clusters) would run on a few threads. The map
        goes into a nested SDFG whose one state becomes ``if (stripes >= threads) {stripes} else {reduced axes
        shared out}`` (:func:`stripe_inside_reduced_axes`, :func:`share_out_reduced_axes`): one check, before
        the map."""
        sdfg = state.sdfg
        sizes = dict(zip(entry.map.params, entry.map.range.size(), strict=True))
        axis, shared_axes = block[-1], [p for p in entry.map.params if p in indexing and p not in block]
        tile = stripe_tile(state, entry, shared_axes, block)
        # The other indexing axes collapse with the stripes and share out with them: qe_regterg's S[k, i] over k and
        # a few stripes of i fills the team
        shares = [f"int_ceil({symbolic.symstr(sizes[axis])}, {symbolic.symstr(tile)})"]
        shares += [f"({symbolic.symstr(sizes[p])})" for p in shared_axes]
        condition = f"{' * '.join(shares)} >= {symbolic.NUM_THREADS_SYMBOL}"
        seed = stripe_seed(state, entry, indexing)
        striped, shared = version_map(
            state, entry, condition, "stripes_or_copies", "stripes", "per_thread_copies", seed
        )
        for region, share in ((striped, None), (shared, share_out_reduced_axes)):
            version = region.start_block
            tops = [n for n in version.scope_children()[None] if isinstance(n, nodes.MapEntry)]
            [top] = [n for n in tops if len(n.map.params) > len(indexing)]
            if share is None:
                top = stripe_inside_reduced_axes(version, top, indexing, block)
            else:
                top = share(version, top, indexing)
            self.visit_scope(version, version.scope_children(), top, True, dtypes.ScheduleType.CPU_Multicore)
            # A seed the version did not take into its stripes is a map of its own
            for other in [n for n in version.scope_children()[None] if isinstance(n, nodes.MapEntry) and n is not top]:
                body_in_parallel, unused, other = self.decide_map(version, other, False, None, version.scope_children())
                self.visit_scope(version, version.scope_children(), other, body_in_parallel, other.map.schedule)

    def version_few_trips(self, state: SDFGState, entry: nodes.MapEntry) -> SDFG | None:
        """Version ``entry`` when it holds the maps of :func:`owning_body_maps`: on no more iterations than
        threads it runs in order and those maps share out, else it shares its own iterations out as any other map.
        Buffers larger than ``compiler.max_stack_array_size`` per thread (:func:`filled_bytes`) keep it in order too.

        :returns: the nested SDFG of the two versions, not yet visited, or ``None`` when ``entry`` is no such map.
        """
        children = state.scope_children()
        maps = owning_body_maps(state, entry, children, self.resolver)
        if not maps or any(interior_transients_to_privatize(inner.sdfg, inner, entry) is None for inner, entry in maps):
            return None
        for inner, body_map in maps:
            privatize_interior_transients(inner.sdfg, inner, body_map)
        SupplyNumThreads().apply_pass(state.sdfg, {})
        condition = f"{symbolic.symstr(entry.map.range.num_elements())} <= {symbolic.NUM_THREADS_SYMBOL}"
        if (filled := filled_bytes(state, entry, children)) != 0:
            limit = Config.get("compiler", "max_stack_array_size")
            condition += f" or {symbolic.symstr(filled)} > {limit} * {symbolic.NUM_THREADS_SYMBOL}"
        few, many = version_map(state, entry, condition, "few_or_many_trips", "few_trips", "many_trips")
        for region in (few, many):
            version = region.start_block
            children = version.scope_children()
            [top] = [n for n in children[None] if isinstance(n, nodes.MapEntry)]
            if region is many:
                top.map.schedule = dtypes.ScheduleType.CPU_Multicore
                continue
            note_sequential(version, top, FEW_TRIPS_REASON.format(count=top.map.range.num_elements()))
            for unused_state, inner in body_maps(version, top, children):
                inner.map.schedule = dtypes.ScheduleType.CPU_Multicore
            if holds_library_nodes(version, top):
                self.in_order.append((version.sdfg, top))
        return few.sdfg

    def loop_serializes(self, state: SDFGState, node: nodes.LibraryNode) -> bool:
        """Whether the sequential loops around ``node`` make its own region unprofitable. A transfer counts a long
        loop that varies its size (:func:`~dace.libraries.standard.helper.is_reentered_cpu_transfer`); any other
        node is a map over a blackbox, and a loop alone is no reason (rule 4: a data segment it reads)."""
        if isinstance(node, (CopyLibraryNode, FillLibraryNode)):
            return is_reentered_cpu_transfer(node, state, self.loop_cache, self.varying_cache)
        return libnode_reads_data_segment(node, state)

    def decide_map(
        self,
        state: SDFGState,
        node: nodes.MapEntry,
        in_parallel: bool,
        enclosing: dtypes.ScheduleType | None,
        children: dict[Any, list[nodes.Node]],
    ) -> tuple[bool, bool, nodes.MapEntry | None]:
        """Set ``node``'s schedule, splitting off the axes it reduces.

        :param state: the state holding ``node``.
        :param node: the map entry to decide.
        :param in_parallel: whether a device-parallel map encloses this map.
        :param enclosing: the schedule of the innermost map enclosing this one, or ``None``.
        :param children: ``state.scope_children()``.
        :returns: whether the map's body runs inside a parallel map, whether the map was split or merged (``children``
            is then stale), and the map entry decided (a merge replaces ``node``).
        """
        schedule = node.map.schedule
        if schedule == dtypes.ScheduleType.Default and enclosing is not None:
            # Another schedule (a GPU kernel, ``Unrolled``) leaves its inner maps to schedule inference
            if enclosing in SEQUENTIAL_UNDER_A_MAP + CPU_PARALLEL_SCHEDULES:
                node.map.schedule = dtypes.ScheduleType.Sequential
            return in_parallel, False, node
        if schedule not in CPU_PARALLEL_SCHEDULES:
            return in_parallel, False, node
        if in_parallel:
            note_sequential(state, node, NESTED_REASON)
            self.pinned += 1
            return True, False, node
        # Only the root SDFG's own top-level maps: a released one hands the team to its body, whose maps may again have
        # few iterations (contour_integral's three slabs inside its 32 points)
        if schedule == dtypes.ScheduleType.Default and state.sdfg.parent_nsdfg_node is None:
            released = release_few_trips(state, node, children, self.resolver)
            if released is not None:
                self.pinned += 1
                if holds_library_nodes(state, node):
                    self.in_order.append((state.sdfg, node))
                whole = [body_map for body_map in released if self.version_few_trips(*body_map) is None]
                for body_map in whole:
                    body_map[1].map.schedule = dtypes.ScheduleType.CPU_Multicore
                return False, len(whole) < len(released), node
            versions = self.version_few_trips(state, node)
            if versions is not None:
                self.pinned += 1
                self.visit_region(versions, False, None)
                return False, True, None
        reshaped = False
        # Counted before a split, which moves trips into the inner maps and not out of the region (a stripe count is
        # the thread count alone)
        count = node.map.range.num_elements() * pinned_inner_trips(node, children)
        if collapsed_dimensions(node.map) <= 1 and reduction_output_params(state, node) is None:
            merged = collapse_onto_injective_scatter(state, node)
            if merged is not node:
                node, reshaped, children = merged, True, state.scope_children()
        if collapsed_dimensions(node.map) <= 1 and (indexing := reduction_output_params(state, node)) is not None:
            block = stripe_block(state, node, indexing)
            if block and state.entry_node(node) is None and copies_pay(state, node, indexing):
                self.version_stripes(state, node, indexing, block)
                self.pinned += 1
                return False, True, None
            node = share_out_indexing_axes(state, node, indexing)
            self.pinned += 1
            reshaped = True
            children = state.scope_children()
            if node.map.schedule == dtypes.ScheduleType.Sequential:
                return False, True, node
        facts = SymbolResolver().facts_at(state, node)
        reason = sequential_reason(state, node, count, facts)
        # Loops the count cannot see pay for the fork at any trip count: no runtime work threshold
        if reason is None and not set_parallel_work_guard(
            state, node, None if nested_loop_work(state, node, facts) else count, facts
        ):
            reason = SMALL_REASON.format(count=count)
        if reason is None:
            node.map.schedule = dtypes.ScheduleType.CPU_Multicore
            mark_owned_folds_nonatomic(state, node)
            # A scatter distinct along every axis (one block of QE's blocked G loop each) needs no atomic either
            if not reshaped:
                mark_nonatomic(state, node, injective_scatters(state, node, set(node.map.params)))
            share_out_past_leading_segments(state, node, facts)
            return True, reshaped, node
        note_sequential(state, node, reason)
        self.pinned += 1
        return False, reshaped, node
