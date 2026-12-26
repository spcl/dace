# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Run a level map as a loop when its own axis is more contiguous than the planes its body sweeps.

Canonicalization lifts every DOALL loop to a map, so a vertical-level loop over plane statements (ICON's
``velocity_tendencies``: ``for jk: acc = 0; for n: acc += w[idx[:, n], jk]; z[:, jk] = acc`` over arrays
laid out ``[nproma, nlev, nblks]``) becomes ``map jk { plane maps over (i, b) }``, the plane maps directly in
its scope or in nested SDFGs there. On a CPU that shares out the LEVELS and walks every plane inside one
thread at a stride of a whole level row: the level index is the more contiguous one, so each element brings in
a cache line for itself alone. At preset M the level-parallel form ran 8.6 times slower than the plane-outer
loop nest numba compiles.

:func:`demote_strided_level_maps` turns such a map back into a sequential loop and inlines the nested SDFGs of
its body, so the plane maps sit at the top level of the loop body.
:class:`~dace.transformation.passes.cpu_specialization.strip_mine_interchange.StripMineInterchange` then
moves the planes' outer axis outside the loop whole (one position per tile) and the nest runs plane-outer,
level next, the contiguous plane axis innermost -- the layout order. Sequentializing a map is always legal;
whether it pays is the stride test (:func:`level_is_more_contiguous`): wherever an access indexes by both, the
map's parameter must be at a provably smaller stride than the outermost parameter of the plane map.

A GPU wants the opposite order. Offloaded as it is, the level map is the kernel, at most ``nlev`` threads each
walking whole planes sequentially, uncoalesced (velocity_tendencies at preset M: 18 s against 187 ms on the CPU).
:func:`demote_uncoalesced_level_maps` demotes a level map whose planes' innermost axis is the more contiguous
one (:func:`plane_is_more_contiguous`), so the offload launches the plane maps, threads along the contiguous axis,
once per level. A level map whose body is per-level work feeding one plane over every level is no host loop of
launches but one coalesced kernel over both: the work sinks into the plane and the two maps collapse
(:class:`~dace.transformation.passes.gpu_specialization.contiguous_axis_to_threads.ContiguousAxisToThreads`).
"""

from collections.abc import Callable
from typing import NamedTuple

from dace import SDFG, cpf_lowering, dtypes, symbolic
from dace.cpf_lowering import LoopClass
from dace.sdfg import nodes, propagation
from dace.sdfg.graph import SubgraphView
from dace.sdfg.state import ControlFlowBlock, ControlFlowRegion, LoopRegion, SDFGState, SymbolResolver
from dace.symbolic_facts import is_small_extent
from dace.transformation.dataflow.map_collapse import MapCollapse
from dace.transformation.dataflow.map_dim_shuffle import MapDimShuffle
from dace.transformation.dataflow.map_expansion import MapExpansion
from dace.transformation.dataflow.map_fission import MapFission
from dace.transformation.dataflow.map_for_loop import MapToForLoop
from dace.transformation.helpers import nest_state_subgraph, small_dimension_params
from dace.transformation.interstate.expand_nested_sdfg_inputs import ExpandNestedSDFGInputs
from dace.transformation.interstate.multistate_inline import InlineMultistateSDFG
from dace.transformation.passes.analysis.loop_analysis import innermost_loop
from dace.transformation.passes.analysis.owner_axes import injective_scatters, rows_owned
from dace.transformation.passes.canonicalize.annotate_loop_kinds import parallel_hint
from dace.transformation.passes.cpu_specialization.decide_cpu_parallel_axes import (
    at_most_one_trip,
    few_trips,
    fills_team,
    wider,
)
from dace.transformation.passes.cpu_specialization.machine import ITERATIONS_PER_THREAD, topology
from dace.transformation.passes.loop_fission import LoopFission, independent_block_groups
from dace.transformation.passes.minimize_access_strides import (
    NO_HOME_SCORE,
    UndecidableStride,
    access_begins,
    score_accesses,
    stride_difference_sign,
)
from dace.transformation.passes.offloading.host_maps import holds_inner_map
from dace.transformation.passes.parallelization.parallelize_loops import parallelize_loop

#: A plane map with the SDFG whose descriptors its accesses name and the state holding it.
Plane = tuple[SDFG, SDFGState, nodes.MapEntry]


def block_planes(block: ControlFlowBlock) -> list[Plane]:
    """The maps at the top level of ``block`` (a state) or of its states (a region), nested SDFGs excluded."""
    states = [block] if isinstance(block, SDFGState) else block.states()
    return [
        (state.sdfg, state, n)
        for state in states
        for n in state.scope_children()[None]
        if isinstance(n, nodes.MapEntry)
    ]


def holds_loop_without_planes(block: ControlFlowBlock) -> bool:
    """Whether ``block`` is or holds a loop that runs no map: scalar statements walked element by element."""
    if not isinstance(block, ControlFlowRegion):
        return False
    loops = [block] if isinstance(block, LoopRegion) else []
    loops += [b for b in block.all_control_flow_blocks() if isinstance(b, LoopRegion)]
    return any(not block_planes(loop) for loop in loops)


def nested_planes(body: SDFG) -> tuple[list[Plane], bool] | None:
    """The plane maps of ``body`` and whether the demoted loop must be distributed first, or ``None``.

    A loop of scalar statements alone -- a reduction over the plane, ``levelmask[jk] |= clip[i, jk, b]`` walked
    element by element -- would run whole in every tile of the demoted nest, so the tiling refuses the loop and
    the demotion would only take the levels' parallelism away. It is acceptable in a block group of the body that
    shares no written data with the plane maps (the groups
    :class:`~dace.transformation.passes.loop_fission.LoopFission` distributes a loop over): that group then runs as
    a loop of its own.
    """
    if not any(holds_loop_without_planes(block) for block in body.nodes()):
        return block_planes(body), False
    groups = independent_block_groups(body)
    if groups is None:
        return None
    planes: list[Plane] = []
    for group in groups:
        group_planes = [plane for block in group for plane in block_planes(block)]
        if group_planes and any(holds_loop_without_planes(block) for block in group):
            return None
        planes += group_planes
    return (planes, True) if planes else None


def share_outer_axis(planes: list[Plane]) -> bool:
    """Whether the outermost axes of ``planes`` have the same extent, up to a constant. One loop over planes of
    unrelated extents (ICON's blocks of edges and blocks of cells) leaves the target only an inner axis they all have,
    64 columns instead of thousands of blocks."""
    extents = [entry.map.range.size()[0] for _, _, entry in planes]
    return all(symbolic.simplify(extent - extents[0]).is_number for extent in extents[1:])


class Level(NamedTuple):
    """What :func:`level_planes` found in a level map's scope."""

    planes: list[Plane]
    #: The demoted loop is distributed, so a group without plane maps, or planes over another outer axis
    #: (:func:`share_outer_axis`), run as a loop of their own.
    distribute: bool


def level_planes(sdfg: SDFG, state: SDFGState, entry: nodes.MapEntry) -> Level | None:
    """The plane maps of the one-parameter, unscheduled map ``entry``: the maps directly in its scope and those of
    the nested SDFGs there. ``None`` when its scope holds a library node or a nested SDFG refuses
    (:func:`nested_planes`); a body that must be distributed is accepted only as the sole node of the scope."""
    if len(entry.map.params) != 1 or entry.map.schedule != dtypes.ScheduleType.Default:
        return None
    children = [n for n in state.scope_children()[entry] if not isinstance(n, (nodes.AccessNode, nodes.MapExit))]
    planes: list[Plane] = []
    distribute = False
    for node in children:
        if isinstance(node, nodes.MapEntry):
            planes.append((sdfg, state, node))
        elif isinstance(node, nodes.NestedSDFG) and node.sdfg is not None:
            inner = nested_planes(node.sdfg)
            if inner is None or (inner[1] and len(children) > 1):
                return None
            planes += inner[0]
            distribute = inner[1]
        elif not isinstance(node, nodes.Tasklet):
            return None
    return Level(planes, distribute or not share_outer_axis(planes))


def level_is_more_contiguous(param: str, planes: list[Plane]) -> bool:
    """Whether ``param`` indexes some access of ``planes`` directly, and on every access that indexes an array by
    both ``param`` and the plane map's outermost parameter, at a provably smaller stride.

    The test is per access because the plane maps index different arrays: an accumulator over ``[nproma,
    nblks_v]`` and a gather from ``vn[idx, jk, blk]`` over ``[nproma, nlev, nblks_e]`` share no extent to compare.
    An access by the plane axis alone does not move with the level and stays in cache across it; a gather by the
    level alone walks one row of the gathered array when the level runs inside (newdxx_g's ``eigts1[na, :]`` per
    atom, under planes over every G-vector). Planes whose every axis is a small extent never pay. A plane that
    reduces into the level's own element (:func:`reduces_into_level_element`) cannot move outside the level loop, so
    it decides nothing: with no other plane, demoting only runs the levels in order (bellman_ford's
    ``min`` over ``j`` per ``i``: 33 times slower). And the threads must be worth what they cost once the levels run in
    order (:func:`pays_for_its_forks`).
    """
    # Planes over SMALL or short literal axes only are per-level work, not planes to interchange outside: the level
    # map stays the parallel axis (warpx_field_gather's 4x4x4 shape taps under the particle map).
    if not any(is_wide(plane) for plane in planes):
        return False
    if not all(pays_for_its_forks(plane) for plane in planes if is_wide(plane)):
        return False
    homed = False
    for owner, state, entry in planes:
        outer = entry.map.params[0]
        if reduces_into_level_element(state, entry, outer):
            continue
        for access in access_begins(state.scope_subgraph(entry, include_entry=True, include_exit=True).edges(), owner):
            scores = score_accesses([access], [param, outer])
            level, plane = scores[param][0], scores[outer][0]
            if level is NO_HOME_SCORE:
                continue
            homed = True
            if plane is NO_HOME_SCORE:
                continue
            try:
                if stride_difference_sign(level, plane) >= 0:
                    return False
            except UndecidableStride:
                return False
        if not row_moves_along_level(owner, state, entry, param):
            return False
    return homed


def pays_for_its_forks(plane: Plane) -> bool:
    """Whether the work ``plane`` shares out per fork covers the fork, if the level map around it ran as a loop.

    The level map opens one team for all its work. In its place, a plane run once per level is tiled around the level
    loop, one team as well. A plane a loop of the level's body runs opens a team per trip of that loop and level, so
    one run of it alone has to fill the team: cloudsc_solver_carry's columns would fork per level over its species.
    """
    owner, state, entry = plane
    # A plane in the level map's own scope shares its state, whose loops are around the level
    if state.entry_node(entry) is not None or innermost_loop(state) is None:
        return True
    team = ITERATIONS_PER_THREAD * topology().physical_cores
    return fills_team(entry.map.range.num_elements(), team, owner.facts())


def row_moves_along_level(owner: SDFG, state: SDFGState, entry: nodes.MapEntry, param: str) -> bool:
    """Whether every access in the level map's own scope that moves a whole row of the plane ``entry`` (a dimension
    spanning its outer range) does so at a smaller stride along the level ``param`` than along that row. A plane that
    fills a row buffer the level map then copies out, kmeans' ``onehot[i, 0:nclusters]``, indexes no array by both
    axes; the copy does, and the level runs across rows."""
    level_entry = state.entry_node(entry)
    if level_entry is None:
        return True
    row = entry.map.range[0]
    for edge in state.scope_subgraph(level_entry, include_entry=False, include_exit=True).edges():
        desc = owner.arrays.get(edge.data.data) if not edge.data.is_empty() else None
        if desc is None or edge.data.subset is None:
            continue
        dims = [d for d, r in enumerate(edge.data.subset.ndrange()) if r == row and d < len(desc.strides)]
        own = [access for access in access_begins([edge], owner) if access[1] is edge.data]
        level = score_accesses(own, [param])[param][0]
        if not dims or level is NO_HOME_SCORE:
            continue
        try:
            if stride_difference_sign(level, abs(desc.strides[dims[0]])) >= 0:
                return False
        except UndecidableStride:
            return False
    return True


def plane_is_more_contiguous(param: str, planes: list[Plane]) -> bool:
    """Whether the innermost parameter of ``planes`` indexes some access directly, and on every access that indexes an
    array by both it and ``param``, at a provably smaller stride: the thread axis a GPU wants is the plane's, not the
    level's (:func:`level_is_more_contiguous` with the roles swapped). A plane whose innermost axis is a literal or
    ``SMALL`` extent (a warp-sized tile) is per-level work and decides nothing; with no wide plane the level map is the
    better grid. newdxx_g's atom map holds a three-wide plane beside planes over every G-vector: the small plane kept
    the atom map the kernel, ``nat`` threads each walking every G-vector. And every wide plane must write a plane
    (:func:`writes_its_plane`): a map reducing into the level's own element is a block reduction, its level map the
    kernel it belongs to."""
    homed = False
    for owner, state, entry in planes:
        begin, end, _ = entry.map.range[-1]
        extent = symbolic.pystr_to_symbolic(end - begin)
        if not symbolic.issymbolic(extent) or symbolic.is_small(extent, owner.facts()):
            continue
        if not writes_its_plane(state, entry):
            return False
        inner = entry.map.params[-1]
        for access in access_begins(state.scope_subgraph(entry, include_entry=True, include_exit=True).edges(), owner):
            scores = score_accesses([access], [param, inner])
            level, plane = scores[param][0], scores[inner][0]
            if plane is NO_HOME_SCORE:
                continue
            homed = True
            if level is NO_HOME_SCORE:
                continue
            try:
                if stride_difference_sign(plane, level) >= 0:
                    return False
            except UndecidableStride:
                return False
    return homed


def few_trip_fold(state: SDFGState, entry: nodes.MapEntry, resolver: SymbolResolver) -> nodes.MapEntry | None:
    """The one long map in the body of the undecided top-level map ``entry`` of few iterations, when every output of
    ``entry`` is a fold of that map into elements its iterations own and no parameter of ``entry`` indexes, and the rest
    of the body only computes small values for it; else ``None``."""
    # Only the maps of the program itself, as for the team a map of few iterations hands on
    if entry.map.schedule != dtypes.ScheduleType.Default or state.sdfg.parent_nsdfg_node is not None:
        return None
    trips = entry.map.range.num_elements()
    facts_of = lambda: resolver.facts_at(state)
    if at_most_one_trip(trips, facts_of) or not few_trips(trips, facts_of):
        return None
    exit_node = state.exit_node(entry)
    body = [n for n in state.scope_children()[entry] if n is not exit_node]
    folds = [n for n in body if isinstance(n, nodes.MapEntry) and wider(n.map.range.num_elements(), trips, facts_of)]
    if len(folds) != 1 or folds[0].map.schedule != dtypes.ScheduleType.Default:
        return None
    (fold,) = folds
    params = set(entry.map.params)
    if {str(s) for s in fold.map.range.free_symbols} & params:
        return None
    if any(e.dst_conn is not None and not e.dst_conn.startswith("IN_") for e in state.in_edges(fold)):
        return None
    scattered = {name for unused, conn, name in injective_scatters(state, fold, set(fold.map.params))}
    for edge in state.in_edges(exit_node):
        if edge.data.is_empty():
            continue
        written = edge.data.get_dst_subset(edge, state)
        if edge.src is not state.exit_node(fold) or edge.data.wcr is None or written is None:
            return None
        if {str(s) for s in written.free_symbols} & params:
            return None
        if edge.data.data not in scattered and not rows_owned(state, fold, edge.data.data):
            return None
    # What the split hands from map to map gets an axis for the few iterations
    held = [state.sdfg.arrays[n.data] for n in body if isinstance(n, nodes.AccessNode)]
    if any(not desc.transient or not is_small_extent(desc.total_size, facts_of()) for desc in held):
        return None
    return fold


def split_off_values(state: SDFGState, entry: nodes.MapEntry, fold: nodes.MapEntry) -> bool:
    """Split the map ``entry`` around ``fold`` into one map that computes the values ``fold`` takes from the body and
    one around ``fold`` alone, if fission allows it: the graph stays as it is otherwise. Whether ``fold`` is now alone
    in its map, which it is from the start without values."""
    exits = (state.exit_node(entry), state.exit_node(fold))
    body = [n for n in state.scope_children()[entry] if n is not fold and n not in exits]
    if not body:
        return True
    handed = [n for n in body if isinstance(n, nodes.AccessNode) and any(e.dst is fold for e in state.out_edges(n))]
    inside = [n for part in body if part not in handed for n in scope_nodes(state, part)]
    if any(e.dst is fold for n in inside for e in state.out_edges(n)):
        return False
    # A value the rest of the values reads too would leave the nested values and enter them again
    if any(e.dst is not fold for n in handed for e in state.out_edges(n)):
        return False
    # Asked before the values are nested, which only takes transients and edges out of fission's sight
    if not MapFission.can_be_applied_to(state.sdfg, map_entry=entry):
        return False
    nest_state_subgraph(state.sdfg, state, SubgraphView(state, inside), name=f"{entry.map.label}_values")
    if not MapFission.can_be_applied_to(state.sdfg, map_entry=entry):
        raise RuntimeError(f"{entry.map.label}: MapFission refused a nest it had accepted")
    MapFission.apply_to(state.sdfg, verify=False, annotate=False, map_entry=entry)
    return True


def scope_nodes(state: SDFGState, node: nodes.Node) -> list[nodes.Node]:
    """``node``, with all of its scope if it is a map entry."""
    if isinstance(node, nodes.EntryNode):
        return list(state.scope_subgraph(node).nodes())
    return [] if isinstance(node, nodes.ExitNode) else [node]


def collapse_with_repeated_fold(sdfg: SDFG, state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Collapse ``entry``'s map of few iterations with the one long fold it repeats; whether it did. QE's sum over the
    atoms around the G vectors, ``map a: { s = f(a); map g: rho[nl[g]] += s * q[g] }``, becomes a map that fills
    ``s[a]`` and one map over ``(a, g)``, whose ``g`` is shared out once with ``a`` inside: what the atoms read at one
    ``g`` is still in the cache for the next atom. As a loop, each atom forked a team and read all of ``q`` from memory
    again (qe_addusxx_g, preset L, 8 threads: 54 against 25 ms). :func:`collapse_into_plane` does not serve here: it
    sinks single tasklets only, and the phase of an atom is itself a small sum, a second map in the body."""
    fold = few_trip_fold(state, entry, SymbolResolver())
    if fold is None or not split_off_values(state, entry, fold):
        return False
    MapCollapse.apply_to(sdfg, outer_map_entry=state.entry_node(fold), inner_map_entry=fold, annotate=False)
    propagation.propagate_memlets_state(sdfg, state)
    return True


def writes_its_plane(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Whether every write leaving the map of ``entry`` is a plain store indexed by its innermost parameter: velocity's
    ``z[b, jk, p] = ...`` per level. A write-conflict resolution or an output free of that parameter reduces the map
    into fewer elements (``b[i] += A[i, j] * x[j]``)."""
    inner = entry.map.params[-1]
    writes = [edge for edge in state.in_edges(state.exit_node(entry)) if not edge.data.is_empty()]
    return bool(writes) and all(
        edge.data.wcr is None and inner in {str(s) for s in edge.data.subset.free_symbols} for edge in writes
    )


def reduces_into_level_element(state: SDFGState, entry: nodes.MapEntry, param: str) -> bool:
    """Whether some write leaving the map of ``entry`` provably lands on elements fixed along ``param``: a direct
    (not dynamic) subset free of it, bellman_ford's ``min`` over ``j`` into ``d[i]``. An indirect scatter
    (``rhoc[nl[ig]] +=``, a dynamic write over the whole array) moves with its index, so it is not one."""
    return any(
        not edge.data.is_empty()
        and not edge.data.dynamic
        and param not in {str(s) for s in edge.data.subset.free_symbols}
        for edge in state.in_edges(state.exit_node(entry))
    )


def spans_every_level(sdfg: SDFG, param: str, plane: Plane) -> bool:
    """Whether ``plane``'s range is the same at every level: free of ``param`` and of any symbol the level's body
    binds itself."""
    owner, entry = plane[0], plane[2]
    for symbol in map(str, entry.map.range.free_symbols):
        if symbol in entry.in_connectors:  # a dynamic range, read from data inside the level
            return False
        if owner is sdfg:
            outer_symbols = {symbol}
        else:
            mapping = owner.parent_nsdfg_node.symbol_mapping
            if symbol not in mapping:
                return False
            outer_symbols = set(map(str, symbolic.pystr_to_symbolic(mapping[symbol]).free_symbols))
        if param in outer_symbols:
            return False
    return True


def is_wide(plane: Plane) -> bool:
    """Whether some axis of ``plane`` is not a small extent (:func:`~dace.symbolic_facts.is_small_extent`)."""
    owner, _, entry = plane
    return not all(
        symbolic.is_small_extent(symbolic.pystr_to_symbolic(end - begin + 1), owner.facts())
        for begin, end, _ in entry.map.range
    )


def some_plane_spans_every_level(sdfg: SDFG, param: str, planes: list[Plane]) -> bool:
    """Whether some wide plane map's range is the same at every level, so the interchange has an axis worth moving
    outside the level loop.

    spmm's row map has one plane, over ``indptr[i]:indptr[i + 1]``, bound from data inside the row: there is nothing
    to move out, and demoting it ran the whole product on one thread. newdxx_g's atom map has planes over every
    G-vector beside one over the atom's own projectors; the G-vector planes move out. cp2k_grid_integrate's task map
    has planes bound from each task's data beside literal ten-coset tables: none is worth moving out, and demoting
    it ran the tasks in order, 619 times slower than numba.
    """
    return any(is_wide(plane) and spans_every_level(sdfg, param, plane) for plane in planes)


def inline_into(nested: nodes.NestedSDFG) -> None:
    """Inline ``nested`` into the state holding it, widening its connectors first where the inliner needs it.

    The holder is ``nested``'s parent SDFG, not the demoted map's: when :class:`MapToForLoop` cannot flatten
    the NestedSDFG it wraps the body in, the loop and the body's nested SDFGs stay inside that wrapper."""
    sdfg = nested.sdfg.parent_sdfg
    if ExpandNestedSDFGInputs.can_be_applied_to(sdfg, nested_sdfg=nested):
        ExpandNestedSDFGInputs.apply_to(sdfg, nested_sdfg=nested, verify=False, save=False)
    if InlineMultistateSDFG.can_be_applied_to(sdfg, nested_sdfg=nested):
        InlineMultistateSDFG.apply_to(sdfg, nested_sdfg=nested, verify=False, save=False)


#: Why a demoted level loop runs in order, after its proof: on a CPU the plane loops inside take the threads.
CPU_DEMOTED_REASON = (
    "its levels run in order so the plane loops inside, along the more contiguous axis, use the threads"
)
#: On a GPU the plane maps inside are the kernels, launched once per level.
GPU_DEMOTED_REASON = "its levels run in order on the host; the plane kernels inside launch once per level"


def demoted_hint(state: SDFGState, entry: nodes.MapEntry, reason: str) -> str:
    """The hint of the loop ``entry`` is demoted to: the map's proof (its own class line, else the one its accesses
    give it), then why the loop runs in order. A demoted map stays parallel; the analysis of the loop would no
    longer see the per-iteration scope its transients had and call it unknown."""
    hint = entry.specialization_hint or ""
    if not hint.startswith(LoopClass.PARALLEL.prefix):
        hint = parallel_hint(state, entry, [])
    first, newline, notes = hint.partition("\n")
    first = first.split(cpf_lowering.NOT_PARALLELIZED)[0]
    return f"{first}{cpf_lowering.NOT_PARALLELIZED}{reason}{newline}{notes}"


def demote(sdfg: SDFG, entry: nodes.MapEntry) -> LoopRegion:
    """Turn the map of ``entry`` into a loop (:class:`~dace.transformation.dataflow.map_for_loop.MapToForLoop`)."""
    state = next(s for s in sdfg.states() if entry in s.nodes())
    to_loop = MapToForLoop()
    to_loop.inline_freed = False  # ``demote_level_maps`` inlines the body nests itself, widening them first
    to_loop.setup_match(
        sdfg, state.parent_graph.cfg_id, state.block_id, {MapToForLoop.map_entry: entry}, 0, override=True
    )
    to_loop.apply(state, sdfg)
    return to_loop.loop_region


def demote_strided_level_maps(sdfg: SDFG) -> int:
    """Turn every top-level level map of ``sdfg``'s own states whose parameter is more contiguous than the planes
    its body sweeps into a sequential loop, the nested SDFGs of its body inlined into the loop. Runs while
    canonicalization's schedules are still ``Default``, before schedule inference. A map that only repeats one long
    fold collapses with it instead (:func:`collapse_with_repeated_fold`).

    :param sdfg: the SDFG to rewrite.
    :returns: how many maps were demoted.
    """
    return demote_level_maps(sdfg, level_is_more_contiguous, CPU_DEMOTED_REASON, collapse=collapse_with_repeated_fold)


def demote_uncoalesced_level_maps(sdfg: SDFG) -> int:
    """Turn every top-level level map of ``sdfg``'s own states whose planes' innermost axis is more contiguous than
    the level into a sequential loop, the nested SDFGs of its body inlined into the loop, so a GPU offload launches
    the planes coalesced instead of the level map. Runs before the offload, while the schedules are ``Default``.

    :param sdfg: the SDFG to rewrite.
    :returns: how many maps were demoted.
    """
    return demote_level_maps(
        sdfg, plane_is_more_contiguous, GPU_DEMOTED_REASON, relift_planeless=True, collapse=collapse_into_plane
    )


def collapse_into_plane(sdfg: SDFG, state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Sink the per-level work of ``entry``'s map into its one plane and collapse the two into one map, the plane's
    contiguous axis innermost; whether it did. cross_entropy_loss's ``log_probs[i, :] = shifted[i, :] - log(s[i])``
    launched one plane kernel per row from the host: the per-row ``log`` kept the level loop out of the plane kernel."""
    # Avoid import loop
    from dace.transformation.passes.gpu_specialization.contiguous_axis_to_threads import ContiguousAxisToThreads

    # A perfect nest stays demoted: the offload moves its level loop into the plane kernel
    if not any(isinstance(n, nodes.Tasklet) for n in state.scope_children()[entry]):
        return False
    return ContiguousAxisToThreads().promote(state, sdfg, entry, MapCollapse(), SymbolResolver())


#: Why a map over a small extent runs sequentially on the host, for a CPF reader.
SMALL_EXTENT_HINT = "parallel -- generated as sequential: small extent ({iterations} iterations)"
SMALL_DIMENSION_HINT = (
    "parallel -- generated as sequential: small dimension ({names}), so the maps inside run as the GPU kernels"
)


def host_code_moves_data(state: SDFGState, children: list[nodes.Node]) -> bool:
    """Whether a tasklet among ``children`` (one scope level of ``state``) reads or writes a data container: kept on
    the host, it moves that container over the bus each iteration.

    A kernel launched from a host loop works on device data; a tasklet beside it runs on the CPU and copies what it
    reads in and what it writes out per iteration (newdxx_g's atom loop read a scalar its inner kernel had reduced on
    the device), which costs more than the few threads of a small kernel save. A tasklet over symbols alone moves
    nothing; a library node is a call issued on device data, and a nested SDFG's code the offload launches itself."""
    return any(
        isinstance(node, nodes.Tasklet)
        and any(edge.data.data is not None for edge in (*state.in_edges(node), *state.out_edges(node)))
        for node in children
    )


def split_out(state: SDFGState, entry: nodes.MapEntry, outer: list[str]) -> nodes.MapEntry:
    """Split the dimensions ``outer`` of ``entry`` out as a map around the rest; return the outer map's entry."""
    order = outer + [param for param in entry.map.params if param not in outer]
    if order != entry.map.params:
        MapDimShuffle.apply_to(state.sdfg, map_entry=entry, options={"parameters": order}, verify=False)
    MapExpansion.apply_to(
        state.sdfg,
        map_entry=entry,
        options={"split_at": len(outer), "inner_schedule": dtypes.ScheduleType.Default},
        verify=False,
    )
    return entry


def collapse_into_inner_map(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Collapse ``entry`` with the one map its body holds when the two are perfectly nested; whether it did."""
    inner = [n for n in state.scope_children()[entry] if isinstance(n, nodes.MapEntry)]
    if len(inner) != 1:
        return False
    where = {"outer_map_entry": entry, "inner_map_entry": inner[0]}
    if not MapCollapse.can_be_applied_to(state.sdfg, **where):
        return False
    MapCollapse.apply_to(state.sdfg, verify=False, **where)
    return True


def small_maps(sdfg: SDFG) -> list[nodes.MapEntry]:
    """The top-level maps of ``sdfg``'s own states to keep on the host, each given the reason it will run
    sequentially: a GPU offload keeps them on the host and launches the maps inside them, not a kernel of a few
    threads that walks whole columns.

    A map around maps is one when its every extent is small (:func:`~dace.symbolic_facts.is_small_extent`: a literal,
    or symbols declared ``SMALL``), or when its every parameter is a block index
    (:func:`~dace.transformation.helpers.small_dimension_params`). A map whose
    parameters are only partly block indices (ICON's ``jb`` x ``jk`` around a map over ``jc``) splits them out as a map
    around the rest. A map with no map inside is never one: the whole nest is the kernel; nor is one whose own code
    reads or writes data outside its inner maps (:func:`host_code_moves_data`): kept on the device, the nest moves no
    data over the bus. Such a map whose body is one
    perfectly nested map collapses with it into one map, which the offload launches once. A
    symbolic extent of default scale (CloudSC's ``NBLOCKS``) stays the grid, and a small map with no map inside stays
    the kernel: its iterations are all the parallelism there is."""
    facts = sdfg.facts()
    found = []
    for state in sdfg.states():
        for entry in list(state.scope_children()[None]):
            if not isinstance(entry, nodes.MapEntry):
                continue
            # A map with no map inside is all parallelism: the offload makes the whole nest one kernel. Splitting its
            # block axis out (ICON's ``jb`` x ``jk`` x ``jc``) would launch a kernel per block from a host loop.
            if not holds_inner_map(state, entry) or host_code_moves_data(state, state.scope_children()[entry]):
                continue
            sizes = [symbolic.pystr_to_symbolic(size) for size in entry.map.range.size()]
            blocks = small_dimension_params(state, entry, set(facts.small))
            if not (blocks or all(is_small_extent(size, facts) for size in sizes)):
                continue
            # One perfectly nested map inside: one map over both, launched once, not a host loop of launches
            if collapse_into_inner_map(state, entry):
                continue
            if 0 < len(blocks) < len(entry.map.params):
                entry = split_out(state, entry, list(blocks))
                sizes = [symbolic.pystr_to_symbolic(size) for size in entry.map.range.size()]
            names = sorted(set().union(*blocks.values())) or sorted(
                {str(free) for size in sizes for free in size.free_symbols}
            )
            entry.specialization_hint = (
                SMALL_DIMENSION_HINT.format(names=", ".join(names))
                if names
                else SMALL_EXTENT_HINT.format(iterations=entry.map.range.num_elements())
            )
            found.append(entry)
    return found


def rejoin_block_maps(sdfg: SDFG) -> int:
    """After the offload, collapse each host map :func:`small_maps` kept whose body became one perfectly nested kernel
    map (ICON's ``jb`` map around the ``jc`` lanes, lifted out of a nested SDFG by the offload) into that kernel: one
    launch over blocks x lanes in place of a launch per block. Returns how many it collapsed."""
    collapsed = 0
    for state in sdfg.states():
        children = state.scope_children()
        for entry in list(children[None]):
            if not (isinstance(entry, nodes.MapEntry) and entry.map.schedule == dtypes.ScheduleType.Sequential):
                continue
            inner = [n for n in children[entry] if isinstance(n, nodes.MapEntry)]
            if len(inner) != 1 or inner[0].map.schedule != dtypes.ScheduleType.GPU_Device:
                continue
            where = {"outer_map_entry": entry, "inner_map_entry": inner[0], "permissive": True}
            if not MapCollapse.can_be_applied_to(sdfg, **where):
                continue
            merged = MapCollapse.apply_to(sdfg, verify=False, **where)[0]
            merged.map.schedule = dtypes.ScheduleType.GPU_Device
            merged.specialization_hint = None
            collapsed += 1
    return collapsed


def demote_level_maps(
    sdfg: SDFG,
    pays: Callable[[str, list[Plane]], bool],
    reason: str,
    relift_planeless: bool = False,
    collapse: Callable[[SDFG, SDFGState, nodes.MapEntry], bool] | None = None,
) -> int:
    """Demote every top-level level map of ``sdfg``'s own states for which ``pays(param, planes)`` holds.

    :param relift_planeless: Lift a group the distribution leaves without plane maps back to a map over the levels.
                             On a GPU that group would otherwise run on the host, element by element.
    :param collapse: Tried on each such map first: a map it collapses with its plane is no longer demoted.
    """
    candidates = []
    for state in sdfg.states():
        for entry in list(state.scope_children()[None]):
            if not isinstance(entry, nodes.MapEntry):
                continue
            level = level_planes(sdfg, state, entry)
            param = entry.map.params[0]
            if (
                level is not None
                and level.planes
                and pays(param, level.planes)
                and some_plane_spans_every_level(sdfg, param, level.planes)
                and not (collapse is not None and collapse(sdfg, state, entry))
            ):
                nested = [n for n in state.scope_children()[entry] if isinstance(n, nodes.NestedSDFG)]
                labels = {plane.map.label for _, _, plane in level.planes}
                candidates.append((entry, nested, level.distribute, labels, demoted_hint(state, entry, reason)))
    # By node, not by state: inlining one body moves the rest of its state's dataflow into a fresh state.
    for entry, nested, distribute, labels, hint in candidates:
        loop = demote(sdfg, entry)
        loop.specialization_hint = hint
        for node in nested:
            inline_into(node)
        # The planes were sequential only because the level map enclosed them; at the top level of the loop body the
        # schedule inference decides them (an 8-column sum demoted over its columns ran its rows on one thread).
        for node, owner in loop.all_nodes_recursive():
            if (
                isinstance(node, nodes.MapEntry)
                and node.map.label in labels
                and owner.entry_node(node) is None
                and node.map.schedule == dtypes.ScheduleType.Sequential
            ):
                node.map.schedule = dtypes.ScheduleType.Default
        if distribute:
            parent = loop.parent_graph
            before = set(parent.nodes())
            LoopFission.fission(loop)
            # The groups split one proven map: each keeps its proof
            for group in parent.nodes():
                if (
                    isinstance(group, LoopRegion)
                    and (group is loop or group not in before)
                    and not group.specialization_hint
                ):
                    group.specialization_hint = hint
            if relift_planeless:
                relift_planeless_groups(sdfg, [b for b in parent.nodes() if b is loop or b not in before])
    return len(candidates)


def relift_planeless_groups(sdfg: SDFG, groups: list[ControlFlowBlock]) -> None:
    """Lift each distributed level loop in ``groups`` that runs no plane map back to a map over the levels.

    Proven: the groups split the body of what was a map over the same levels, so their iterations are independent
    whether or not the probe can reconstruct it (velocity_tendencies' ``levelmask`` loop sets ``mask[jk]`` under a
    guard inside a sifted block loop)."""
    for group in groups:
        if isinstance(group, LoopRegion) and not block_planes(group) and holds_loop_without_planes(group):
            parallelize_loop(sdfg, group, proven=True)
