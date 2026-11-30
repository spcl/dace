# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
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
from collections.abc import Callable
from typing import Any

import sympy

from dace import SDFG, Config, Memlet, cpf_lowering, data, dtypes, properties, subsets, symbolic
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, SDFGState, SymbolResolver
from dace.symbolic_facts import SMALL_CONSTANT_EXTENT, prove
from dace.transformation import pass_pipeline as ppl
from dace.transformation.helpers import share_out_past_leading_small_axes, small_map_axes
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.canonicalize.annotate_loop_kinds import parallel_hint
from dace.transformation.passes.cpu_specialization.machine import ITERATIONS_PER_THREAD, topology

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
    """The iterations of the deepest chain of sequential maps in ``entry``'s body: ``Sequential`` ones (a reduced
    axis split off) and the unscheduled ones a parallel ``entry`` makes sequential. The region ``entry`` opens pays
    for them."""
    trips = [
        child.map.range.num_elements() * pinned_inner_trips(child, children)
        for child in children[entry]
        if isinstance(child, nodes.MapEntry) and child.map.schedule in SEQUENTIAL_UNDER_A_MAP
    ]
    return trips[0] if len(trips) == 1 else 1


def set_parallel_work_guard(state: SDFGState, entry: nodes.MapEntry, count: Any) -> None:
    """Let a symbolic map use a team only when its runtime work reaches the configured threshold."""
    min_work = int(Config.get("compiler", "cpu", "parallel_min_work_per_region"))
    can_guard = (
        min_work > 0
        and symbolic.issymbolic(count)
        and {str(free) for free in sympy.sympify(count).free_symbols} <= state.sdfg.symbols.keys()
    )
    entry.map.omp_parallel_if = f"({count}) >= {min_work}" if can_guard else None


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


def innermost_loop(state: SDFGState) -> LoopRegion | None:
    """The innermost ``LoopRegion`` enclosing ``state``, crossing nested-SDFG boundaries, or ``None``."""
    region = state.parent_graph
    while region is not None:
        if isinstance(region, LoopRegion):
            return region
        if isinstance(region, SDFG):
            parent = region.parent
            region = parent.parent_graph if parent is not None else None
        else:
            region = region.parent_graph
    return None


def in_sequential_loop(state: SDFGState) -> bool:
    """Whether a ``LoopRegion`` encloses ``state``, crossing nested-SDFG boundaries."""
    return innermost_loop(state) is not None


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
    loop = innermost_loop(state)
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
    if {str(free) for free in sympy.sympify(count).free_symbols} == {symbolic.NUM_THREADS_SYMBOL}:
        return True
    upper = symbolic.numeric_bounds(count)[1]
    if upper is not None and upper < SMALL_CONSTANT_EXTENT:
        return True
    return at_most_one_trip(count, lambda: facts)


def sequential_reason(state: SDFGState, entry: nodes.MapEntry, count: Any, facts: symbolic.Facts) -> str | None:
    """Why the host map of ``entry``, ``count`` iterations, runs on one thread: too few iterations
    (:func:`small_count`), or ranges read from data inside a sequential loop (:func:`data_segments`) with only a
    small extent besides, which would fork once per trip over a few elements; ``None`` when a team shares it out. A
    data segment times a large extent (``0:notcnv`` bands of ``0:nnr`` grid points) is large work."""
    if small_count(count, facts):
        return SMALL_REASON.format(count=count)
    loop = innermost_loop(state)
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
    element it folds (a complex sum has no atomic, so an ``omp critical`` each)."""
    if any(edge.data.wcr is not None for edge in state.in_edges(state.exit_node(entry))):
        return False
    body = state.scope_subgraph(entry, include_entry=False, include_exit=False).nodes()
    inner = body + [m for n in body if isinstance(n, nodes.NestedSDFG) for m, owner in n.sdfg.all_nodes_recursive()]
    for node in inner:
        if isinstance(node, nodes.LibraryNode):
            return True
        if isinstance(node, nodes.MapEntry) and not small_count(node.map.range.num_elements(), facts):
            return True
    return False


def share_out_past_leading_segments(state: SDFGState, entry: nodes.MapEntry, facts: symbolic.Facts) -> None:
    """Collapse the leading data-segment axes of a parallel ``entry`` with its first larger one (an OpenMP
    ``collapse``), as for leading ``SMALL`` axes: the segment alone holds a handful of iterations to share out."""
    if entry.map.collapse > 1 or innermost_loop(state) is None:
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
    entry.map.collapse = lead + 1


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


def privatize_interior_transients(owner: SDFG, state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Give every transient the inside of ``entry``'s scope shares with another scope a descriptor of its own, so
    a parallel schedule allocates it per iteration; ``False`` (and nothing renamed) if one of them is read there
    before the scope writes it.

    Code generation allocates a transient at the scope common to all of its access nodes. Under a sequential
    parent, map fusion's per-element scalars may share one name across two maps of the same body, and are then
    declared once outside both: harmless while each map runs on one thread, a data race once one is shared out
    (``cloudsc_monolith``'s peeled level, ``__map_fusion_zmfdn_0``). A copy that every use in the scope writes
    before reading carries no value in from the other scope, so renaming it there is exact.
    """
    interior = state.scope_subgraph(entry, include_entry=False, include_exit=False).nodes()
    names: dict[str, list[nodes.AccessNode]] = {}
    for node in interior:
        if isinstance(node, nodes.AccessNode) and owner.arrays[node.data].transient:
            names.setdefault(node.data, []).append(node)
    inside = {id(node) for node in interior}
    shared = []
    for name, local in names.items():
        if all(id(n) in inside for st in owner.states() for n in st.data_nodes() if n.data == name):
            continue
        written = [n for n in local if any(not e.data.is_empty() for e in state.in_edges(n))]
        if isinstance(owner.arrays[name], data.View) or len(written) != len(local):
            return False
        # A memlet names its container on every edge of its path (a copy ``s -> map entry -> t`` is named ``t``
        # through the entry), so the whole tree is renamed; one ending at an access of the container outside the
        # scope would then name the wrong container.
        path_edges = [
            tree.edge
            for node in local
            for edge in state.all_edges(node)
            for tree in state.memlet_tree(edge).root().traverse_children(include_self=True)
            if tree.edge.data.data == name
        ]
        if any(
            isinstance(end, nodes.AccessNode) and end.data == name and id(end) not in inside
            for e in path_edges
            for end in (e.src, e.dst)
        ):
            return False
        shared.append((name, local, path_edges))
    for name, local, path_edges in shared:
        fresh = owner.add_datadesc(name, copy.deepcopy(owner.arrays[name]), find_new_name=True)
        for node in local:
            node.data = fresh
        for edge in path_edges:
            edge.data.data = fresh
    return True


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
) -> bool:
    """Make the unscheduled top-level map ``wrapper`` ``Sequential``, and the maps directly in its body (or at the
    top of a nested SDFG there) ``CPU_Multicore``, when it runs at most one iteration, or fewer than a team has
    threads (:func:`few_trips`) or indexes ``SMALL`` dimensions only (:func:`~dace.transformation.helpers.small_map_axes`),
    and one of those maps shares out more (:func:`wider`): the team goes to the inner maps. A body map whose scope reads a shared transient before writing it stays unscheduled, and so sequential
    (:func:`privatize_interior_transients`).

    :returns: whether ``wrapper`` was released.
    """
    count = wrapper.map.range.num_elements()
    facts_of = lambda: resolver.facts_at(state)
    one_trip = at_most_one_trip(count, facts_of)
    # A block map over ``start_blk:end_blk``, read from data, is as small as the block dimension it indexes
    if not one_trip and not few_trips(count, facts_of) and not all(small_map_axes(state, wrapper, resolver)):
        return False
    # Only unscheduled maps can take the team: one already ``Sequential`` (a split-off reduced axis) cannot
    body = [(state.sdfg, state, n) for n in children[wrapper] if unscheduled_map(n)]
    for nested in [n for n in children[wrapper] if isinstance(n, nodes.NestedSDFG) and n.sdfg is not None]:
        for inner_state in nested.sdfg.states():
            body += [(nested.sdfg, inner_state, n) for n in inner_state.scope_children()[None] if unscheduled_map(n)]
    if not one_trip and not any(wider(e.map.range.num_elements(), count, facts_of) for _, _, e in body):
        return False
    note_sequential(state, wrapper, ONE_TRIP_REASON if one_trip else FEW_TRIPS_REASON.format(count=count))
    for owner, body_state, entry in body:
        if privatize_interior_transients(owner, body_state, entry):
            entry.map.schedule = dtypes.ScheduleType.CPU_Multicore
    return True


def fills_team(trips: Any, team: int, facts: symbolic.Facts) -> bool:
    """Whether ``trips`` is provably at least ``team``, from the relations alone (no scale assumption)."""
    if not symbolic.issymbolic(trips):
        return trips >= team
    return prove(symbolic.Relation(symbolic.RelationKind.LE, sympy.Integer(team), sympy.sympify(trips)), facts) is (
        symbolic.Truth.TRUE
    )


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
    joins the collapse: it moves into an inner ``Sequential`` map, which ``MarkSIMDMaps`` vectorizes. Of the maps that
    reduce, only a data-dependent scatter into an output no axis indexes (:func:`scatters_unindexed`) is collapsed,
    over every axis it needs, the innermost included: it does not vectorize, and ``addusxx_g``'s scatter over
    ``(ntyp, nat, ngms)`` would otherwise share out its one or two species alone. An axis whose range reads an earlier
    one ends the collapse.

    :returns: whether ``entry`` was collapsed.
    """
    from dace.transformation.dataflow import MapExpansion  # Avoid an import cycle
    from dace.transformation.passes.mark_simd_maps import map_has_wcr

    params, ranges = entry.map.params, entry.map.range
    reduces = map_has_wcr(state, entry)
    if reduces and not scatters_unindexed(state, entry):
        return False
    if entry.map.collapse > 1 or len(params) < (2 if reduces else 3):
        return False
    team, facts = ITERATIONS_PER_THREAD * topology().physical_cores, resolver.facts_at(state, entry)
    sizes, depth = ranges.size(), 1
    trips = sizes[0]
    last = len(params) if reduces else len(params) - 1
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
    entry.map.collapse = depth
    return True


def unscheduled_map(node: nodes.Node) -> bool:
    """Whether ``node`` is a map entry whose schedule is not decided yet (``Default``)."""
    return isinstance(node, nodes.MapEntry) and node.map.schedule == dtypes.ScheduleType.Default


def reduction_output_params(state: SDFGState, entry: nodes.MapEntry) -> set[str] | None:
    """The parameters of ``entry`` that index its write-conflict-resolved outputs.

    ``None`` when there is nothing to split: no such output, outputs indexed by DIFFERENT parameters
    (no one order serves them all), every parameter indexes them (no axis is reduced) or none does
    (a reduction to one element, which OpenMP's ``reduction`` clause already serves), or a data-dependent
    scatter of rows (a dynamic write whose first dimension no parameter indexes, cp2k_trs4's
    ``sink[x0[i0], t0, t1]``): its parallel axis is the one that scatters, which
    :class:`~dace.transformation.passes.cpu_specialization.range_privatize_scatter_reductions.RangePrivatizeScatterReductions`
    serves by rows.
    """
    params = set(entry.map.params)
    indexing: set[str] | None = None
    for edge in state.in_edges(state.exit_node(entry)):
        if edge.data.is_empty() or edge.data.wcr is None:
            continue
        begin, end, _ = edge.data.subset.ndrange()[0]
        used = {str(symbol) for symbol in edge.data.subset.free_symbols} & params
        if edge.data.dynamic and begin != end and not ({str(s) for s in edge.data.subset[0][0].free_symbols} & params):
            used = injective_scatter_params(state, entry, edge)
            if not used:
                return None
        if indexing is not None and used != indexing:
            return None
        indexing = used
    if not indexing or indexing == params:
        return None
    return indexing


def injective_scatter_params(
    state: SDFGState, entry: nodes.MapEntry, edge: MultiConnectorEdge, chain: list[nodes.MapEntry] | None = None
) -> set[str]:
    """The parameters of ``entry`` along which every write a nested SDFG makes through ``edge`` lands on a distinct
    element: the write's index is loaded from an array with pairwise distinct entries (an ``INJECTIVE`` fact), at an
    argument that moves with one axis ``p`` of ``entry`` alone, and whose range over the maps between ``entry`` and
    the nested SDFG is disjoint across ``p``. QE ``addusxx_g``'s ``rhoc[nl[ig]] += aux[na, ig]`` over ``(ig, na)`` is
    distinct in ``ig`` and reduced over ``na``; its blocked form over ``(iblock, na)`` with ``ig`` in
    ``[iblock * bs, min(NGMS, (iblock + 1) * bs))`` inside is distinct in ``iblock``. Empty when ``edge`` does not
    come out of a nested SDFG. ``chain`` (``entry`` and the maps perfectly nested in it, outermost first) counts
    the axes of all of them as ``entry``'s, for a nest :func:`collapse_onto_injective_scatter` would merge."""
    # Avoid an import cycle: the dataflow transformations import the passes.
    from dace.transformation.dataflow.wcr_conversion import (
        injective_entries,
        loaded_from_injective_point,
        read_only_outward,
    )
    from dace.transformation.passes.analysis.smt_dependence import prove_disjoint_write_ranges

    path = state.memlet_path(edge)
    nsdfg, conn = path[0].src, path[0].src_conn
    if not isinstance(nsdfg, nodes.NestedSDFG) or conn is None:
        return set()
    own = chain if chain is not None else [entry]
    own_exits = [state.exit_node(e) for e in own]
    inner_maps = [e.dst for e in path if isinstance(e.dst, nodes.MapExit) and e.dst not in own_exits]
    inner_ranges = {
        param: rng for exit_node in inner_maps for param, rng in zip(exit_node.map.params, exit_node.map.range)
    }
    own_ranges = {param: rng for e in own for param, rng in zip(e.map.params, e.map.range)}
    params = set(own_ranges)
    inner = nsdfg.sdfg
    writes = [
        e.data.get_dst_subset(e, st)
        for st in inner.states()
        for dn in st.data_nodes()
        if dn.data == conn
        for e in st.in_edges(dn)
        if not e.data.is_empty()
    ]
    if not writes or any(w is None for w in writes):
        return set()
    loops = {r.loop_variable for r in inner.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)}
    bindings = [(e, k, v) for e in inner.all_interstate_edges(recursive=True) for k, v in e.data.assignments.items()]
    assigned = {k for key, k, value in bindings}
    found: set[str] | None = None
    for write in writes:
        axes: set[str] = set()
        for begin, end, step in write.ndrange():
            name = str(begin)
            binding = [(e, v) for e, k, v in bindings if k == name]
            # One assignment and no outer binding: that assignment is the index's only definition, so every write
            # through it stores at the loaded element, also when a guard (QE's ``ityp(na) == nt``) encloses both
            if begin != end or len(binding) != 1 or name in nsdfg.symbol_mapping:
                continue
            load = symbolic.pystr_to_symbolic(binding[0][1])
            if not isinstance(load, symbolic.Subscript) or len(load.args) != 2:
                continue
            array, index = str(load.args[0]), load.args[1]
            if array not in inner.arrays or not read_only_outward(inner, array):
                continue
            # The argument in the names of ``entry``'s state
            mapping = {}
            ok = True
            for sym in index.free_symbols:
                if str(sym) in assigned or str(sym) in loops or str(sym) not in nsdfg.symbol_mapping:
                    ok = False
                    break
                mapping[sym] = symbolic.pystr_to_symbolic(nsdfg.symbol_mapping[str(sym)])
            if not ok:
                continue
            outer_index = index.subs(mapping, simultaneous=True)
            # the range the inner maps sweep, which a begin such as ``iblock * bs`` ties to an outer axis
            lo, hi = outer_index, outer_index
            for param, (rb, re, rs) in inner_ranges.items():
                sym = next((t for t in outer_index.free_symbols if str(t) == param), None)
                if sym is None:
                    continue
                slope = sympy.diff(outer_index, sym)
                if rs != 1 or not slope.is_number or slope <= 0:
                    ok = False
                    break
                lo, hi = lo.subs(sym, rb), hi.subs(sym, re)
            if not ok:
                continue
            direct = injective_entries(inner, binding[0][0].src, array)
            offset = None if direct else injective_connector_offset(state, nsdfg, array)
            moving = {str(t) for t in lo.free_symbols | hi.free_symbols} & params
            if len(moving) != 1 and offset is not None:
                moving = {str(t) for t in (lo + offset).free_symbols | (hi + offset).free_symbols} & params
            if len(moving) != 1:
                continue
            (p,) = moving
            if not direct and not loaded_from_injective_point(inner, array, {p}):
                if offset is None:
                    continue
                lo, hi = lo + offset, hi + offset
            p_begin, p_end, p_step = own_ranges[p]
            if prove_disjoint_write_ranges(lo, hi, p, p_begin, p_end, p_step) is True:
                axes.add(p)
        found = axes if found is None else found & axes
    return found or set()


def injective_connector_offset(state: SDFGState, nsdfg: nodes.NestedSDFG, name: str) -> Any:
    """Where connector ``name`` of ``nsdfg`` starts in a one-dimensional caller array whose entries are pairwise
    distinct (``INJECTIVE`` without sentinel) and that nothing writes, or ``None``: entry ``x`` of the connector is
    then entry ``offset + x`` of that array."""
    from dace.transformation.dataflow.wcr_conversion import injective_entries, read_only_outward

    edges = [e for e in state.in_edges(nsdfg) if e.dst_conn == name and e.data.data is not None]
    if len(edges) != 1 or edges[0].data.subset is None or len(edges[0].data.subset) != 1:
        return None
    source = state.memlet_path(edges[0])[0].src
    if not isinstance(source, nodes.AccessNode) or source.data != edges[0].data.data:
        return None
    if not read_only_outward(state.sdfg, source.data) or not injective_entries(state.sdfg, state, source.data):
        return None
    return edges[0].data.subset[0][0]


def injective_scatters(
    state: SDFGState, entry: nodes.MapEntry, indexing: set[str]
) -> list[tuple[nodes.NestedSDFG, str, str]]:
    """``(nested SDFG, connector, container)`` of each dynamic write-conflict-resolved output of ``entry`` whose
    scatter is distinct along the ``indexing`` axes (:func:`injective_scatter_params`)."""
    return [
        (state.memlet_path(edge)[0].src, state.memlet_path(edge)[0].src_conn, edge.data.data)
        for edge in state.in_edges(state.exit_node(entry))
        if not edge.data.is_empty()
        and edge.data.wcr is not None
        and edge.data.dynamic
        and indexing <= injective_scatter_params(state, entry, edge)
    ]


def collapse_onto_injective_scatter(state: SDFGState, entry: nodes.MapEntry) -> nodes.MapEntry:
    """Merge the maps perfectly nested in ``entry`` into it when a dynamic write-conflict-resolved output of the nest
    is distinct along an inner map's axis only (:func:`injective_scatter_params` over the whole nest): rule 2 can then
    share that axis out and walk the outer ones inside, without atomics. QE ``addusxx_g``'s nest over ``(nt, na, ig)``
    scatters ``rhoc[nl[ig]]``: before the merge, ``(nt, na)`` reduced into the whole of ``rhoc``.

    :returns: the merged map entry, or ``entry`` unchanged.
    """
    from dace.transformation.dataflow import MapCollapse  # Avoid an import cycle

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


def mark_nonatomic(state: SDFGState, entry: nodes.MapEntry, scatters: list[tuple[nodes.NestedSDFG, str, str]]) -> None:
    """Marks non-atomic each scatter of ``scatters``: its writes in the nested SDFG and the edges out of ``entry``'s
    exit. With the distinct axes shared out and the others walked in order inside, no two threads update
    one element. The edges of the inner sequential maps keep their marks, so their loop notes still name the
    reduction."""
    names = {name for nsdfg, conn, name in scatters}
    for edge in state.out_edges(state.exit_node(entry)):
        if edge.data.wcr is not None and edge.data.data in names:
            edge.data.wcr_nonatomic = True
    for nsdfg, conn, scattered in scatters:
        for inner in nsdfg.sdfg.states():
            for edge in inner.edges():
                if edge.data.wcr is not None and edge.data.data == conn:
                    edge.data.wcr_nonatomic = True


def owned_by_iteration(subset: subsets.Subset, params: list[str]) -> bool:
    """Whether ``subset`` is one element, distinct per iteration of the map over ``params``: every parameter is, plus
    a term free of parameters, the index of a dimension of its own, and the other dimensions name no parameter."""
    owners: list[str] = []
    for begin, end, step in subset.ndrange():
        if symbolic.simplify(begin - end) != 0:
            return False
        index = symbolic.pystr_to_symbolic(begin)
        named = [s for s in index.free_symbols if str(s) in params]
        if not named:
            continue
        rest = symbolic.simplify(index - named[0])
        if len(named) != 1 or any(str(s) in params for s in rest.free_symbols):
            return False
        owners.append(str(named[0]))
    return sorted(owners) == sorted(params)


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
        and owned_by_iteration(edge.data.subset, entry.map.params)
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
    from dace.transformation.dataflow import MapDimShuffle, MapExpansion  # Avoid an import cycle

    order = [p for p in entry.map.params if p in indexing] + [p for p in entry.map.params if p not in indexing]
    inverted = small_indexing_axes(state, entry, indexing)
    distinct = [] if inverted else injective_scatters(state, entry, indexing)
    # An injective scatter keeps the plain split, which writes it without atomics (``mark_nonatomic`` below)
    axis = None if inverted or distinct else contiguous_indexing_axis(state, entry, indexing)
    if axis is not None:
        return stripe_inside_reduced_axes(state, entry, indexing, axis)
    if order != entry.map.params:
        MapDimShuffle.apply_to(state.sdfg, map_entry=entry, options={"parameters": order}, save=False)
    if inverted:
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
    MapExpansion.apply_to(
        state.sdfg,
        map_entry=entry,
        options={"inner_schedule": dtypes.ScheduleType.Sequential, "split_at": len(indexing)},
        save=False,
    )
    entry.map.collapse = len(indexing)
    mark_nonatomic(state, entry, distinct)
    accumulate_in_registers(state, entry)
    return entry


def accumulate_in_registers(state: SDFGState, entry: nodes.MapEntry) -> None:
    """Accumulate every write-conflict-resolved output of the inner map ``entry`` walks its reduced axes in into a
    ``Register`` transient seeded with the operator's identity, resolved into the output once per iteration of
    ``entry``: every reduced iteration updates the same elements, so the sum stays in a register, not in memory
    (examinimd's per-atom force over its neighbours). Not for an output the scope also reads."""
    from dace.frontend.operations import detect_reduction_type  # Avoid an import cycle
    from dace.transformation.dataflow.local_storage import OutLocalStorage
    from dace.transformation.dataflow.map_fusion_helper import scope_accesses

    sdfg, outer_exit = state.sdfg, state.exit_node(entry)
    inner = next(e.dst for e in state.out_edges(entry) if isinstance(e.dst, nodes.MapEntry))
    inner_exit = state.exit_node(inner)
    read = {name for name, _ in scope_accesses(state, entry, outer_exit)[0]}
    edges = [e for e in state.edges_between(inner_exit, outer_exit) if not e.data.is_empty()]
    for edge in edges:
        name = edge.data.data
        if edge.data.wcr is None or edge.data.dynamic or None in read or name in read:
            continue
        # A register holds a literal number of elements: not a scatter's whole row (``out[j, idx[j, i]]``)
        if [e.data.data for e in edges].count(name) != 1 or symbolic.issymbolic(edge.data.subset.num_elements()):
            continue
        identity = dtypes.reduction_identity(sdfg.arrays[name].dtype, detect_reduction_type(edge.data.wcr))
        if identity is None:
            continue
        acc = OutLocalStorage.apply_to(
            sdfg, {"array": name, "prefix": "__acc_"}, verify=False, save=False, node_a=inner_exit, node_b=outer_exit
        )
        shape = sdfg.arrays[acc.data].shape
        sdfg.arrays[acc.data].storage = dtypes.StorageType.Register
        ranges = {f"__a{d}": f"0:{size}" for d, size in enumerate(shape) if size != 1}
        index = ", ".join(f"__a{d}" if size != 1 else "0" for d, size in enumerate(shape))
        seeded = state.add_access(acc.data)
        out = {"__out": Memlet(f"{acc.data}[{index}]")}
        if ranges:
            _, first, _ = state.add_mapped_tasklet(
                "accumulator_init",
                ranges,
                {},
                f"__out = {identity}",
                out,
                external_edges=True,
                output_nodes={acc.data: seeded},
                schedule=dtypes.ScheduleType.Sequential,
            )
        else:
            first = state.add_tasklet("accumulator_init", {}, {"__out"}, f"__out = {identity}")
            state.add_edge(first, "__out", seeded, None, out["__out"])
        state.add_nedge(entry, first, Memlet())
        state.add_nedge(seeded, inner, Memlet())


def contiguous_indexing_axis(state: SDFGState, entry: nodes.MapEntry, indexing: set[str]) -> str | None:
    """The indexing axis of ``entry`` the body reads at a smaller stride than every reduced axis (by the scores of
    :func:`~dace.transformation.passes.minimize_stride_permutation.min_stride_order`: at most, and not the same
    stride, since an extent may be one), when the top-level SDFG's
    thread count sizes its stripes; else ``None``. Sharing it out whole walks the reduced axes across the
    contiguous one: a column argmax reading ``h[i0, i1]`` down each column ``i1``."""
    from dace.transformation.passes.canonicalize.supply_num_threads import SupplyNumThreads
    from dace.transformation.passes.minimize_stride_permutation import (  # Avoid an import cycle
        UndecidableStride,
        score_indexed_strides,
        stride_difference_sign,
    )

    # Ingestion declares the thread count, and pruning drops it again while nothing reads it; a nested SDFG would
    # need it mapped in
    if state.sdfg.parent_sdfg is None:
        SupplyNumThreads().apply_pass(state.sdfg, {})
    if symbolic.NUM_THREADS_SYMBOL not in state.sdfg.symbols:
        return None
    params = entry.map.params
    body = state.scope_subgraph(entry, include_entry=True, include_exit=True)
    scores = score_indexed_strides(body.edges(), state.sdfg, params)

    def finer(p: str, r: str) -> bool:
        # A tie on the smallest stride (both read a vector contiguously) goes to the sum over all accesses: kmeans'
        # ``onehot[i0, i1]`` is contiguous in ``i1`` and ``nclusters`` apart in ``i0``, beside ``labels[i0]``
        if scores[p][0] != scores[r][0]:
            return stride_difference_sign(scores[p][0], scores[r][0]) <= 0
        return scores[p][1] != scores[r][1] and stride_difference_sign(scores[p][1], scores[r][1]) < 0

    try:
        axes = [p for p in params if p in indexing and all(finer(p, r) for r in params if r not in indexing)]
    except UndecidableStride:
        return None
    return axes[-1] if axes else None


def stripe_inside_reduced_axes(
    state: SDFGState, entry: nodes.MapEntry, indexing: set[str], axis: str
) -> nodes.MapEntry:
    """Share ``entry``'s indexing axes out with ``axis`` cut into stripes (the strip-mined tile of
    :func:`~dace.transformation.passes.cpu_specialization.strip_mine_interchange.tile_size`), and walk the reduced
    axes, then the stripe of ``axis``, in an inner ``Sequential`` map: every write stays in the one iteration owning
    its stripe, and the innermost loop runs along the contiguous axis.

    :returns: the map entry sharing out the stripes and the other indexing axes.
    """
    from dace.transformation.dataflow import MapCollapse, MapDimShuffle, MapExpansion, StripMining
    from dace.transformation.passes.cpu_specialization.strip_mine_interchange import Cut, tile_size

    sdfg, params, schedule = state.sdfg, entry.map.params, entry.map.schedule
    body = state.scope_subgraph(entry)
    per_position = sum(
        sdfg.arrays[e.data.data].dtype.bytes
        for e in body.edges()
        if not e.data.is_empty() and axis in {str(s) for s in e.data.subset.free_symbols}
    )
    tile = tile_size(Cut([], entry.map.range.size()[params.index(axis)], True, per_position))
    StripMining.apply_to(sdfg, map_entry=entry, options={"dim_idx": params.index(axis), "tile_size": tile}, save=False)
    stripes = state.entry_node(entry)
    others = [p for p in entry.map.params if p in indexing and p != axis]
    order = others + [p for p in entry.map.params if p not in indexing] + [axis]
    MapDimShuffle.apply_to(sdfg, map_entry=entry, options={"parameters": order}, save=False)
    inner = entry
    if others:
        MapExpansion.apply_to(
            sdfg,
            map_entry=entry,
            options={"inner_schedule": dtypes.ScheduleType.Sequential, "split_at": len(others)},
            save=False,
        )
        inner = next(e.dst for e in state.out_edges(entry) if isinstance(e.dst, nodes.MapEntry))
        stripes, _ = MapCollapse.apply_to(sdfg, outer_map_entry=stripes, inner_map_entry=entry, save=False)
    stripes.map.schedule = schedule
    stripes.map.collapse = len(indexing)
    inner.map.schedule = dtypes.ScheduleType.Sequential
    # The stripes cut ``axis`` into disjoint ranges, so a fold into an element the indexing axes name has one writer
    owned = [
        edge
        for edge in state.scope_subgraph(stripes, include_entry=False, include_exit=False).edges()
        if edge.data.wcr is not None and owned_by_iteration(edge.data.subset, sorted(indexing))
    ]
    names = {edge.data.data for edge in owned}
    for edge in owned + state.out_edges(state.exit_node(stripes)):
        if edge.data.wcr is not None and edge.data.data in names:
            edge.data.wcr_nonatomic = True
    return stripes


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
        self.visit_region(sdfg, False, None)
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
            if isinstance(node, nodes.MapEntry):
                body_in_parallel, reshaped, node = self.decide_map(state, node, in_parallel, enclosing, children)
                if reshaped:
                    children = state.scope_children()
                # A map left to schedule inference leaves its body to it too
                inner = enclosing if node.map.schedule == dtypes.ScheduleType.Default else node.map.schedule
                self.visit_scope(state, children, node, body_in_parallel, inner)
            elif isinstance(node, nodes.LibraryNode):
                # A node whose work per entry is the chunk an enclosing loop hands it (FindFirst) opts out of
                # the loop half of the re-entry rule; an enclosing parallel map still serializes it.
                loop_reentry = node.serial_on_loop_reentry
                if node.schedule in CPU_PARALLEL_SCHEDULES and (
                    in_parallel or (loop_reentry and self.loop_serializes(state, node))
                ):
                    node.schedule = dtypes.ScheduleType.Sequential
                    self.pinned += 1
            elif isinstance(node, nodes.NestedSDFG) and node.sdfg is not None:
                self.visit_region(node.sdfg, in_parallel, enclosing)

    def loop_serializes(self, state: SDFGState, node: nodes.LibraryNode) -> bool:
        """Whether the sequential loops around ``node`` make its own region unprofitable. A transfer counts a long
        loop that varies its size (:func:`~dace.libraries.standard.helper.is_reentered_cpu_transfer`); any other
        node is a map over a blackbox, and a loop alone is no reason (rule 4: a data segment it reads)."""
        from dace.libraries.standard.helper import is_reentered_cpu_transfer
        from dace.libraries.standard.nodes.copy import CopyLibraryNode
        from dace.libraries.standard.nodes.fill import FillLibraryNode
        from dace.transformation.auto.auto_optimize import libnode_reads_data_segment  # Avoid an import cycle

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
    ) -> tuple[bool, bool, nodes.MapEntry]:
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
        # Only the root SDFG's own top-level maps: a released one hands the team to its body
        if (
            schedule == dtypes.ScheduleType.Default
            and state.sdfg.parent_nsdfg_node is None
            and release_few_trips(state, node, children, self.resolver)
        ):
            self.pinned += 1
            return False, False, node
        reshaped = False
        # Counted before a split, which moves trips into the inner maps and not out of the region (a stripe count is
        # the thread count alone)
        count = node.map.range.num_elements() * pinned_inner_trips(node, children)
        if node.map.collapse <= 1 and reduction_output_params(state, node) is None:
            merged = collapse_onto_injective_scatter(state, node)
            if merged is not node:
                node, reshaped, children = merged, True, state.scope_children()
        if node.map.collapse <= 1 and (indexing := reduction_output_params(state, node)) is not None:
            node = share_out_indexing_axes(state, node, indexing)
            self.pinned += 1
            reshaped = True
            children = state.scope_children()
            if node.map.schedule == dtypes.ScheduleType.Sequential:
                return False, True, node
        facts = SymbolResolver().facts_at(state, node)
        reason = sequential_reason(state, node, count, facts)
        if reason is None:
            node.map.schedule = dtypes.ScheduleType.CPU_Multicore
            set_parallel_work_guard(state, node, count)
            mark_owned_folds_nonatomic(state, node)
            # A scatter distinct along every axis (one block of QE's blocked G loop each) needs no atomic either
            if not reshaped:
                mark_nonatomic(state, node, injective_scatters(state, node, set(node.map.params)))
            share_out_past_leading_segments(state, node, facts)
            return True, reshaped, node
        note_sequential(state, node, reason)
        self.pinned += 1
        return False, reshaped, node
