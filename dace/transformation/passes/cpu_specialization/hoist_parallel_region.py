# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Open the OpenMP team ONCE for a whole sequential loop instead of once per trip.

A sequential loop wrapped around a parallel map is the shape almost every stencil and recurrence
kernel canonicalizes to: the loop carries the dependence, the map is the DOALL dimension under it.
Codegen emits a ``#pragma omp parallel for`` for the map, so the region is opened and closed on
EVERY trip of the loop::

    for (j = 1; j < N; j++) {
        #pragma omp parallel for simd
        for (i = 0; i < N - 1; i++) { ... }
    }

At the sizes these kernels run, the trip count is the array extent: tsvc ``s115`` forks 22,819
times, and at roughly 10 us of fork/join each that is ~230 ms of a 320 ms kernel. Two further costs
ride along -- the team is re-created per trip, so nothing a thread warmed stays warm and nothing
pins a thread to the quadrant whose pages it touched.

This pass emits the same computation with ONE region::

    #pragma omp parallel
    {
        for (j = 1; j < N; j++) {
            #pragma omp for simd
            for (i = 0; i < N - 1; i++) { ... }
        }
    }

It does so entirely through schedules, using machinery the CPU target already has: the loop is
outlined into a nested SDFG (:func:`~dace.transformation.helpers.nest_sdfg_subgraph`) and that node
is wrapped in a one-iteration ``CPU_Persistent`` map, which codegen emits as a bare
``#pragma omp parallel``. The maps inside then see a ``CPU_Persistent`` scope above them
(``is_in_scope``, which crosses nested-SDFG boundaries) and emit ``#pragma omp for``. No new
codegen rule, no new pragma.

Legality
--------

``#pragma omp parallel for X`` is by definition ``#pragma omp parallel { #pragma omp for X }``, so
the rewrite changes NOTHING about which thread runs which iteration, nor about the barriers: each
``omp for`` keeps its implicit exit barrier exactly where the ``parallel for``'s join barrier was.
The rewrite is therefore semantics-preserving for ANY dependence structure, loop-carried ones
included -- which is the point, because that is the case a band-and-``nowait`` scheme cannot serve.

What DOES change is that every statement of the loop body which is not inside a worksharing
construct is executed by all P threads instead of once. Hence the two conditions this pass demands:

**(H) Replication-freedom.** Every statement the loop body executes lies inside a ``CPU_Multicore``
map scope. Access nodes and map entries/exits emit nothing. Every thread evaluates the control flow
(loop headers, branch conditions, interstate assignments) itself, and the threads agree on it only when
no thread can write what it reads before all have read it; no barrier precedes the next trip's first
write. So a loop whose control flow may read an element the loop writes in that trip or a later one is
refused (:func:`control_flow_reads_written`), save a scalar each thread computes for itself
(:func:`replicable_tasklets`). What does emit a statement at a state's top level is repaired where it can be and
refused where it cannot:

- a ``Tasklet`` is wrapped in its own one-iteration ``CPU_Multicore`` map (an ``omp for`` over one
  iteration -- run once, by one thread, with a barrier after);
- a ``Sequential`` map with no parallel map inside it -- one ``cpu_specialize`` sequentialized for
  its size -- becomes a worksharing map: inside the team it costs one barrier, not a fork. One that reduces into
  its outputs is refused: shared out, each of its updates would become an atomic (:func:`sequential_leaf_map`);
- an edge between two ACCESS NODES copying one element is an assignment statement, run as one (a tasklet);
- an edge between two ACCESS NODES is a bulk copy, the statement that does not look like one:
  ``jacobi_2d``'s ``A[1:N-1, 1:N-1] = B[1:N-1, 1:N-1]`` is two access nodes and a memlet, and
  replicated it has every thread write the whole array with no barrier before the next trip reads
  it. It becomes a worksharing map over the copied elements; a copy that re-linearizes has no
  element-for-element map and is refused;
- a library node whose expansion is one map over its output's elements (``np.where``'s
  ``MergeLibraryNode``, a ``FillLibraryNode``) is expanded into that map and shared out;
- a ``Reduce`` over provably few elements (:func:`small_reduction`, ``np.sum`` of a 3-vector) is a statement
  like a tasklet: it runs sequentially in a one-iteration ``CPU_Multicore`` map, once, with a barrier after.
  Refused, an atom loop (``newdxx_g``) runs its small maps as per-atom ``parallel for`` and its hot map on one
  thread;
- any other library node, and any nested SDFG, is refused.

:func:`share_out_bulk_statements` makes the repairs. A loop is hoisted only if it already holds a
``CPU_Multicore`` map: one whose maps the cost model all made sequential has nothing worth a team. And
a repair is a barrier every time it runs, so each must run in a loop that also runs a worksharing map
whose fork the team saves (:func:`repairs_amortized`).

**(T) No accidental privatization.** Outlining moves a transient that nothing outside the loop
observes INTO the nest, where it is declared inside the parallel region -- one copy per thread. That
is exactly right for the per-iteration scalars a map body is built from, and it is what makes the
rewrite free: they never leave their ``omp for``. It is wrong for a transient that hands a value
from one ``omp for`` to the NEXT, and such a transient is recognisable without any dataflow
analysis, because value passing between two map scopes has to go through an access node at the
state's TOP level. Those stay in the enclosing SDFG and cross into the nest as connectors
(:func:`top_level_loop_locals`), so they are allocated before the region opens and the team shares
them; a ``Persistent`` / ``Global`` one lives in the state struct and is shared already.

Not done here, deliberately
---------------------------

Dropping the barrier (``nowait``) is a separate rewrite, and a much narrower one. For a partition
``B_1..B_P`` of the map's index space and ``R_p(k)`` / ``W_p(k)`` the read / write footprints of
band ``p`` at trip ``k``, ``nowait`` is legal iff

    R_p(k+1) INTERSECT (UNION_q W_q(k))  SUBSET-OF  W_p(k)     for every p and k,

that is, everything a band re-reads from the previous trip it wrote itself. Since ``P`` is not known
until run time the condition has to hold for EVERY partition, which reduces to a local test on the
memlets: every loop-carried dependence must be at distance zero in the map's own parameter -- the
recurrence runs along the sequential axis and nothing else.

tsvc ``s233`` satisfies it (both its recurrences run along the sequential axis, so a band's reads
stay inside the band), and so do ``s231`` and ``s235``. ``s119`` (``aa[i,j] = aa[i-1,j-1] + ...``)
and ``wf_diff_skew`` (``a[i-1,j+1]``) violate it by ONE element at the band boundary; ``s115`` reads
a scalar every band needs but only one band writes. There only a point-to-point handshake -- a real
doacross -- is correct. This pass therefore emits no ``nowait`` at all: the barrier is what makes it
safe for any dependence structure, and telling the two cases apart needs a predicate and an emission
point that do not exist yet (``dace/codegen/targets/cpu.py`` carries the matching
``TODO(later): barriers and map_header += " nowait"``).
"""

import ast
import copy
from typing import Any

import sympy
from ordered_set import OrderedSet

from dace import SDFG, Memlet, data, dtypes, properties, subsets, symbolic
from dace.frontend.python import astutils
from dace.libraries.standard.nodes import FillLibraryNode, MergeLibraryNode, Reduce
from dace.sdfg import memlet_utils, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge, SubgraphView
from dace.sdfg.performance_evaluation.work_depth import call_cost
from dace.sdfg.propagation import propagate_subset
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    BreakBlock,
    ConditionalBlock,
    ContinueBlock,
    LoopRegion,
    ReturnBlock,
    SDFGState,
    SymbolResolver,
    is_written,
)
from dace.sdfg.type_inference import KNOWN_FUNCTIONS
from dace.sdfg.utils import data_in_edges
from dace.symbolic import as_basic
from dace.transformation import helpers as xfh
from dace.transformation import pass_pipeline as ppl
from dace.transformation.interstate import InlineSDFG
from dace.transformation.interstate.loop_peeling import propagate_memlets_of_states
from dace.transformation.interstate.loop_to_map import value_interval
from dace.transformation.interstate.move_loop_into_map import wrap_code_node_in_unit_map
from dace.transformation.passes.analysis.loop_analysis import enclosing_loops, get_loop_stride, upward_exposed_reads
from dace.transformation.passes.cpu_specialization.decide_cpu_parallel_axes import (
    SMALL_REASON,
    nested_loop_work,
    note_sequential,
    small_count,
    without_sequential_note,
)
from dace.transformation.passes.cpu_specialization.interchange_loops_into_lane_maps import unfold_small_maps
from dace.transformation.passes.cpu_specialization.machine import give_team
from dace.transformation.passes.loop_fission import LoopFission, block_rw, independent_block_groups
from dace.transformation.passes.remove_views import RemoveViews

#: The schedule whose maps become ``#pragma omp for`` once a ``CPU_Persistent`` scope encloses them.
#: ``Default`` is not accepted: this pass runs after ``cpu_specialize`` has resolved every schedule,
#: so a map still carrying ``Default`` here is one nothing decided and not one to reason about.
WORKSHARED = dtypes.ScheduleType.CPU_Multicore

#: Transient lifetimes that keep ONE instance for the whole program, wherever the descriptor sits.
#: A transient of any other lifetime that moves into the outlined nest is declared inside the
#: parallel region and becomes thread-private -- condition (T).
SHARED_LIFETIMES = (
    dtypes.AllocationLifetime.Persistent,
    dtypes.AllocationLifetime.Global,
    dtypes.AllocationLifetime.External,
)


#: Iterations of work per thread of a hoisted team: the team takes one thread per this many. A team that a loop opens
#: again between other parallel maps takes all threads above this many, else one (:func:`reopened_among_others`).
PARALLEL_MIN_WORK_PER_THREAD = 1024


def top_level_nodes(state: SDFGState) -> list[nodes.Node]:
    """The nodes of ``state`` that no map scope encloses -- the ones a hoisted team would replicate.

    :param state: the state to inspect.
    :returns: the state's scope-free nodes, in the state's own node order.
    """
    scopes = state.scope_dict()
    return [n for n in state.nodes() if scopes[n] is None]


def binds_a_view(edge: MultiConnectorEdge[Memlet], state: SDFGState) -> bool:
    """Whether ``edge`` is the edge a view reads its data off: an alias, which emits no statement."""
    return any(
        isinstance(node.desc(state.sdfg), data.View) and sdutil.get_view_edge(state, node) is edge
        for node in (edge.src, edge.dst)
    )


def bulk_copies(state: SDFGState) -> list[MultiConnectorEdge[Memlet]]:
    """The edges of ``state`` that copy between two access nodes outside every map scope."""
    scopes = state.scope_dict()
    return [
        edge
        for edge in state.edges()
        if isinstance(edge.src, nodes.AccessNode)
        and isinstance(edge.dst, nodes.AccessNode)
        and not edge.data.is_empty()
        and scopes[edge.src] is None
        and not binds_a_view(edge, state)
    ]


def copy_subsets(edge: MultiConnectorEdge[Memlet], state: SDFGState) -> tuple[subsets.Subset, subsets.Subset]:
    """The source and target subsets of the copy ``edge``; a side the memlet leaves implicit is its whole container."""
    sdfg = state.sdfg
    return (
        edge.data.get_src_subset(edge, state) or subsets.Range.from_array(edge.src.desc(sdfg)),
        edge.data.get_dst_subset(edge, state) or subsets.Range.from_array(edge.dst.desc(sdfg)),
    )


def element_copy(edge: MultiConnectorEdge[Memlet], state: SDFGState) -> bool:
    """Whether the copy ``edge`` moves one element: a statement like an assignment tasklet, run as one."""
    return edge.data.wcr is None and all(subset.num_elements_exact() == 1 for subset in copy_subsets(edge, state))


def copy_as_assignment(edge: MultiConnectorEdge[Memlet], state: SDFGState) -> nodes.Tasklet:
    """Run the element copy ``edge`` as an assignment tasklet, which the team treats like any statement."""
    source, target = copy_subsets(edge, state)
    tasklet = state.add_tasklet(f"copy_{edge.src.data}_{edge.dst.data}", {"__inp"}, {"__out"}, "__out = __inp")
    state.add_edge(edge.src, edge.src_conn, tasklet, "__inp", Memlet(data=edge.src.data, subset=copy.deepcopy(source)))
    state.add_edge(tasklet, "__out", edge.dst, edge.dst_conn, Memlet(data=edge.dst.data, subset=copy.deepcopy(target)))
    state.remove_edge(edge)
    return tasklet


def shares_out_as_a_map(edge: MultiConnectorEdge[Memlet], state: SDFGState) -> bool:
    """Whether the copy ``edge`` becomes a map that writes each element once: plain arrays on both sides,
    no accumulation, and the same extents once unit dimensions are dropped (no re-linearization)."""
    sdfg = state.sdfg
    if edge.data.wcr is not None:
        return False
    if any(isinstance(node.desc(sdfg), data.View) for node in (edge.src, edge.dst)):
        return False
    if not memlet_utils.can_memlet_be_turned_into_a_map(edge, state, sdfg):
        return False
    source, target = copy_subsets(edge, state)
    extents = [[size for size in subset.size() if size != 1] for subset in (source, target)]
    return bool(extents[0]) and [str(e) for e in extents[0]] == [str(e) for e in extents[1]]


def elementwise(node: nodes.Node) -> bool:
    """Whether ``node`` is a library node whose ``pure`` expansion is one map over its output's elements."""
    return isinstance(node, (FillLibraryNode, MergeLibraryNode))


def small_reduction(node: nodes.Node, state: SDFGState, resolver: SymbolResolver) -> bool:
    """Whether ``node`` is a ``Reduce`` over provably few input elements (``DecideCpuParallelAxes``' notion of
    small): one thread finishes it in about the time a fork takes, so in a team it is a statement run once.

    :param node: a node at the top level of ``state``.
    :param state: the state holding ``node``.
    :param resolver: gives the facts at ``node``.
    :returns: ``True`` if ``node`` may run as a one-iteration worksharing map.
    """
    if not isinstance(node, Reduce):
        return False
    edges = data_in_edges(state, node)
    if len(edges) != 1:
        return False
    subset = edges[0].data.get_dst_subset(edges[0], state) or edges[0].data.subset
    return subset is not None and small_count(subset.num_elements(), resolver.facts_at(state, node))


def expand_in_place(node: nodes.LibraryNode, state: SDFGState, implementation: str = "pure") -> list[nodes.MapEntry]:
    """Expand the elementwise ``node`` with its map ``implementation`` and inline the result.

    :returns: the map entries the expansion brought in.
    """
    before = set(state.nodes())
    node.expand(state, implementation)
    nested = next(n for n in state.nodes() if n not in before and isinstance(n, nodes.NestedSDFG))
    inner_maps = [n for n, _ in nested.sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]
    InlineSDFG.apply_to(state.sdfg, nested_sdfg=nested, verify=False, save=False)
    return inner_maps


def reads_by_data(sdfg: SDFG) -> dict[str, list[subsets.Subset | None]]:
    """Every read of every data container of ``sdfg`` (not of its nests), as the subset it reads over the
    maps around it; an accumulating write reads too."""
    reads: dict[str, list[subsets.Subset | None]] = {}
    facts = sdfg.facts()

    def over_scopes(subset: subsets.Subset | None, node: nodes.AccessNode, scope: dict) -> subsets.Subset | None:
        memlet = Memlet(data=node.data, subset=subset)
        entry = scope[node]
        while entry is not None and subset is not None:
            memlet = propagate_subset([memlet], node.desc(sdfg), entry.map.params, entry.map.range, facts)
            entry = scope[entry]
        return memlet.subset

    for state in sdfg.states():
        scope = state.scope_dict()
        for node in state.data_nodes():
            for edge in state.out_edges(node):
                if not edge.data.is_empty():
                    subset = edge.data.get_src_subset(edge, state)
                    reads.setdefault(node.data, []).append(over_scopes(subset, node, scope))
            for edge in state.in_edges(node):
                if edge.data.wcr is not None:
                    subset = edge.data.get_dst_subset(edge, state)
                    reads.setdefault(node.data, []).append(over_scopes(subset, node, scope))
    return reads


def whole_fill_hull(
    fill: FillLibraryNode, state: SDFGState, reads: dict[str, list[subsets.Subset | None]], inputs: set[str]
) -> subsets.Subset | None:
    """The part of a transient that ``fill`` must write when it fills the whole array: the hull of its
    ``reads``. ``None`` unless that hull is a strict part of the array and names only ``inputs`` -- the
    symbols the SDFG is called with, the only ones known wherever the fill runs.

    Nobody observes what the fill writes outside the hull, and only the hull has the extent the rest of
    the loop body is tiled on (``psum_solqa[:] = 0`` beside ``[kidia-1:kfdia]``).
    """
    outputs = state.out_edges(fill)
    if len(outputs) != 1 or not isinstance(outputs[0].dst, nodes.AccessNode):
        return None
    edge = outputs[0]
    desc = edge.dst.desc(state.sdfg)
    full = subsets.Range.from_array(desc)
    parts = reads.get(edge.dst.data, [])
    if not desc.transient or isinstance(desc, data.View) or edge.data.get_dst_subset(edge, state) != full:
        return None
    if not parts or any(part is None for part in parts):
        return None
    hull = parts[0]
    for part in parts[1:]:
        hull = subsets.union(hull, part, state.sdfg.facts()) if hull is not None else None
    if hull is None or str(hull) == str(full) or not hull.free_symbols <= inputs:
        return None
    return hull


def narrow_whole_fills(sdfg: SDFG) -> int:
    """Shrink every whole-array fill of a transient in ``sdfg`` and its nests to the hull of the
    transient's reads (:func:`whole_fill_hull`). Run before any loop is outlined: a nest's boundary
    memlet is the union of what it touches, and would widen every hull it is part of.

    :returns: how many fills were narrowed.
    """
    # Avoid import loop: strip_mine_interchange builds on this module
    from dace.transformation.passes.cpu_specialization.strip_mine_interchange import control_flow_reads

    narrowed = 0
    for owner in sdfg.all_sdfgs_recursive():
        reads = inputs = control = None
        for state in owner.states():
            for node in [n for n in state.nodes() if isinstance(n, FillLibraryNode)]:
                if reads is None or inputs is None or control is None:
                    reads, inputs = reads_by_data(owner), owner.free_symbols
                    control = OrderedSet(name for name, indices in control_flow_reads(owner))
                hull = whole_fill_hull(node, state, reads, inputs)
                # A read by control flow (``c = t[0]``) is not among ``reads``, so the hull would leave it unfilled
                if hull is not None and state.out_edges(node)[0].dst.data not in control:
                    (edge,) = state.out_edges(node)
                    edge.data.subset = copy.deepcopy(hull)  # the hull may be a read memlet's own subset
                    narrowed += 1
    return narrowed


def split_shared_views(sdfg: SDFG, loop: LoopRegion) -> None:
    """Give every view ``loop`` shares with the rest of ``sdfg`` its own descriptor inside the loop.

    A view holds no data and is bound per access node, so renaming the uses in the loop's states changes
    nothing -- and outlining can then move the view into the nest with its binding, where as a connector
    it would have none.
    """
    private = loop_local_transients(sdfg, loop)
    renamed: dict[str, str] = {}
    for block in loop.all_control_flow_blocks():
        if not isinstance(block, SDFGState):
            continue
        shared = {n.data for n in block.data_nodes() if isinstance(n.desc(sdfg), data.View) and n.data not in private}
        for name in sorted(shared):
            if name not in renamed:
                renamed[name] = sdfg.add_datadesc(f"{name}_loop", copy.deepcopy(sdfg.arrays[name]), find_new_name=True)
        if shared:
            block.replace_dict({name: renamed[name] for name in shared})


def sequential_leaf_map(node: nodes.Node, state: SDFGState) -> bool:
    """Whether ``node`` enters a ``Sequential`` map with no parallel map anywhere inside it and no reduction out of it.

    A write-conflict-resolved write out of the map is a plain update while the map is sequential; shared out, every
    such write becomes an atomic, two into a complex element (QE vexx's ``jblock`` map
    accumulating ``deexx`` and ``result_d``: 2.2x on one thread, slower on every team size). This repair privatizes
    no reduction, so the map stays sequential and its loop is refused."""
    if not isinstance(node, nodes.MapEntry) or node.map.schedule != dtypes.ScheduleType.Sequential:
        return False
    if any(edge.data.wcr is not None for edge in state.in_edges(state.exit_node(node))):
        return False
    body = map_body(node, state)
    if any(isinstance(n, nodes.MapEntry) and n.map.schedule != dtypes.ScheduleType.Sequential for n, owner in body):
        return False
    return private_scratch(node, state, body) is not None


def map_body(entry: nodes.MapEntry, state: SDFGState) -> list[tuple[nodes.Node, SDFGState]]:
    """Every node in ``entry``'s scope, nested SDFGs included, with the state that holds it."""
    inner = state.scope_subgraph(entry).nodes()
    nested = [n.sdfg for n in inner if isinstance(n, nodes.NestedSDFG)]
    return [(n, state) for n in inner] + [(m, parent) for sd in nested for m, parent in sd.all_nodes_recursive()]


def private_scratch(
    entry: nodes.MapEntry, state: SDFGState, body: list[tuple[nodes.Node, SDFGState]]
) -> list[tuple[SDFG, str]] | None:
    """The ``Persistent`` transients the map body writes, which an ``omp for`` makes thread-private by returning them
    to a ``Scope`` lifetime, or ``None`` if a shared one is not the body's alone.

    ``finalize_transient_storage`` makes a map body's scratch ``Persistent`` (one instance in the state struct) while
    its map is still sequential (QE vexx's ``vc_d`` per ``jblock``). A map is parallel by definition, so an iteration
    cannot carry a value in a buffer only the body touches: each thread may hold its own. A ``Global`` or
    ``External`` buffer, or one the SDFG also touches outside the map, keeps its one instance and refuses."""
    scope = {id(n) for n, parent in body if parent is state}
    found: dict[tuple[int, str], tuple[SDFG, str]] = {}
    for node, parent in body:
        if not isinstance(node, nodes.AccessNode) or not is_written(parent, node):
            continue
        desc = node.desc(parent.sdfg)
        if not desc.transient or desc.lifetime not in SHARED_LIFETIMES:
            continue
        if desc.lifetime != dtypes.AllocationLifetime.Persistent:
            return None
        # A nested SDFG of the body is the body's alone; the map's own SDFG may touch the buffer elsewhere
        if parent.sdfg is state.sdfg and any(
            n.data == node.data and id(n) not in scope for s in state.sdfg.states() for n in s.data_nodes()
        ):
            return None
        found[(id(parent.sdfg), node.data)] = (parent.sdfg, node.data)
    return list(found.values())


def privatize_scratch(entry: nodes.MapEntry, state: SDFGState) -> None:
    """Give every thread of ``entry``'s ``omp for`` its own copy of the scratch :func:`private_scratch` names.

    A scratch of the map's own SDFG returns to a ``Scope`` lifetime. One of a nested SDFG moves up to the nested SDFG
    the map calls (:func:`lift_scratch`), allocated once per map iteration: left where it is, a loop inside the body
    allocates it (and faults its pages in) on every trip -- vexx's ``vc_d`` 128 times per call, 2.2x the runtime."""
    bodies = {
        id(n.sdfg) for n in state.scope_children()[entry] if isinstance(n, nodes.NestedSDFG) and n.sdfg is not None
    }
    for sdfg, name in private_scratch(entry, state, map_body(entry, state)) or []:
        if sdfg is state.sdfg:
            sdfg.arrays[name].lifetime = dtypes.AllocationLifetime.Automatic
            continue
        while id(sdfg) not in bodies and lifts(sdfg, name):
            sdfg, name = lift_scratch(sdfg, name)
        sdfg.arrays[name].lifetime = dtypes.AllocationLifetime.SDFG


def lifts(sdfg: SDFG, name: str) -> bool:
    """Whether ``sdfg``'s transient ``name`` can be declared in the parent SDFG instead: the nested SDFG node sits at
    its state's top level and maps every symbol the descriptor names to itself.

    shortcut: a renaming symbol mapping or a node under a map keeps the scratch where it is; substitute the mapping
    into the descriptor and route through the scope exits when a kernel needs it."""
    node, parent = sdfg.parent_nsdfg_node, sdfg.parent
    if node is None or parent is None or parent.entry_node(node) is not None:
        return False
    names = {str(s) for s in sdfg.arrays[name].free_symbols}
    return all(str(node.symbol_mapping.get(s, "")) == s for s in names) and names <= {
        str(s) for s in parent.sdfg.free_symbols
    }


def lift_scratch(sdfg: SDFG, name: str) -> tuple[SDFG, str]:
    """Declare ``sdfg``'s transient ``name`` in the parent SDFG and hand it to the nested SDFG node as an output.

    :returns: the parent SDFG and the descriptor's name there."""
    node, parent = sdfg.parent_nsdfg_node, sdfg.parent
    outer = parent.sdfg.add_datadesc(name, copy.deepcopy(sdfg.arrays[name]), find_new_name=True)
    sdfg.arrays[name].transient = False
    node.add_out_connector(name)
    parent.add_edge(node, name, parent.add_write(outer), None, Memlet.from_array(outer, parent.sdfg.arrays[outer]))
    return parent.sdfg, outer


def shares_real_work(
    entry: nodes.MapEntry, state: SDFGState, resolver: SymbolResolver, memo: dict[nodes.MapEntry, bool]
) -> bool:
    """Whether a worksharing map pays for a team: it, or a map its body runs (nested SDFGs included), has an axis
    that is not provably ``SMALL``. A one-trip map, or a nest over small static extents only, splits nothing
    across the threads and costs a barrier. ``memo`` keeps the verdicts while the graph is unchanged."""
    if entry not in memo:
        memo[entry] = _shares_real_work(entry, state, resolver)
    return memo[entry]


def _shares_real_work(entry: nodes.MapEntry, state: SDFGState, resolver: SymbolResolver) -> bool:
    if not all(xfh.small_map_axes(state, entry, resolver)):
        return True
    for node in state.scope_subgraph(entry, include_entry=False, include_exit=False).nodes():
        if isinstance(node, nodes.MapEntry) and not all(xfh.small_map_axes(state, node, resolver)):
            return True
        if isinstance(node, nodes.NestedSDFG):
            for inner, inner_state in node.sdfg.all_nodes_recursive():
                if isinstance(inner, nodes.MapEntry) and not all(xfh.small_map_axes(inner_state, inner, resolver)):
                    return True
    return False


def nested_team(node: nodes.Node) -> nodes.MapEntry | None:
    """The team map of ``node`` if it is a nested SDFG that is one thread team (an expanded CPU ``ScatterReduce``): one
    state holding access nodes and one unit ``CPU_Persistent`` map; else ``None``."""
    if not isinstance(node, nodes.NestedSDFG) or len(node.sdfg.nodes()) != 1:
        return None
    state = node.sdfg.nodes()[0]
    if not isinstance(state, SDFGState):
        return None
    entries = [n for n in state.nodes() if isinstance(n, nodes.MapEntry)]
    if len(entries) != 1 or entries[0].map.schedule != dtypes.ScheduleType.CPU_Persistent:
        return None
    if entries[0].map.range.num_elements() != 1:
        return None
    if any(not isinstance(n, nodes.AccessNode) for n in top_level_nodes(state) if n is not entries[0]):
        return None
    return entries[0]


def join_team(entry: nodes.MapEntry, state: SDFGState) -> None:
    """Run the team of ``entry`` on the threads of the enclosing team: every thread runs its body, whose maps share
    their iterations out among them, then waits for the others where the team's own region would have ended."""
    entry.map.schedule = dtypes.ScheduleType.Sequential
    barrier = state.add_tasklet(f"{entry.map.label}_join", {}, {}, "#pragma omp barrier", language=dtypes.Language.CPP)
    state.add_nedge(state.exit_node(entry), barrier, Memlet())


def lift_team_shared(node: nodes.NestedSDFG, block: SDFGState, nsdfg: nodes.NestedSDFG, state: SDFGState) -> None:
    """Move any team-shared transient declared in ``node`` outside the hoisted team ``nsdfg`` in ``state``: after
    :func:`join_team`, every thread enters ``node``, so a transient left there would become thread-private."""
    team_sdfg = node.sdfg
    transients = [(name, desc) for name, desc in list(team_sdfg.arrays.items()) if desc.transient]
    for name, desc in transients:
        outer_desc = copy.deepcopy(desc)
        outer_desc.transient = True
        outer_name = state.sdfg.add_datadesc(name, outer_desc, find_new_name=True)
        mid_desc = copy.deepcopy(desc)
        mid_desc.transient = False
        nsdfg.sdfg.add_datadesc(outer_name, mid_desc)
        desc.transient = False
        node.add_out_connector(name)
        nsdfg.add_out_connector(outer_name)
        block.add_edge(
            node, name, block.add_write(outer_name), None, Memlet.from_array(outer_name, nsdfg.sdfg.arrays[outer_name])
        )
        state.add_edge(
            nsdfg,
            outer_name,
            state.add_write(outer_name),
            None,
            Memlet.from_array(outer_name, state.sdfg.arrays[outer_name]),
        )


def replication_free(loop: LoopRegion, resolver: SymbolResolver, memo: dict[nodes.MapEntry, bool]) -> bool:
    """Condition (H): every statement at the top level of ``loop``'s states is a worksharing map or one
    :func:`share_out_bulk_statements` repairs, and at least one worksharing map is there already.

    :param loop: the candidate loop region.
    :param resolver: shared with :func:`repairs_amortized` for one candidate.
    :param memo: :func:`shares_real_work` verdicts, shared likewise.
    :returns: ``True`` if, once repaired, a team around ``loop`` replicates no statement.
    """
    worksharing = False
    for block in loop.all_control_flow_blocks():
        if isinstance(block, (BreakBlock, ContinueBlock, ReturnBlock)):
            return False
        if not isinstance(block, SDFGState):
            continue
        if not all(element_copy(edge, block) or shares_out_as_a_map(edge, block) for edge in bulk_copies(block)):
            return False
        for node in top_level_nodes(block):
            if (
                isinstance(node, (nodes.AccessNode, nodes.Tasklet))
                or elementwise(node)
                or small_reduction(node, block, resolver)
            ):
                continue
            # A team of its own joins the loop's team: its maps share their iterations out among those threads
            if nested_team(node) is not None:
                worksharing = True
                continue
            if isinstance(node, (nodes.MapEntry, nodes.MapExit)) and node.map.schedule == WORKSHARED:
                entry = block.entry_node(node) if isinstance(node, nodes.MapExit) else node
                worksharing = worksharing or shares_real_work(entry, block, resolver, memo)
                continue
            entry = block.entry_node(node) if isinstance(node, nodes.MapExit) else node
            if not sequential_leaf_map(entry, block):
                return False
    return worksharing


def unfold_maps_over_teams(loop: LoopRegion) -> bool:
    """Turn each small top-level map of ``loop``'s body that holds maps into a loop
    (:func:`~dace.transformation.passes.cpu_specialization.interchange_loops_into_lane_maps.unfold_small_maps`).

    Sequential, such a map forks a team per iteration for the maps it holds, and :func:`replication_free` refuses
    it; unfolded, those maps are statements of the body like the others (graupel's species maps inside its level
    loop). The loop runs the same iterations in the same order either way.

    :returns: whether a map was unfolded.
    """
    if not unfold_small_maps(loop, None, loop.sdfg.facts()):
        return False
    # The checks that follow read the loop's memlets, and only the loop changed
    propagate_memlets_of_states(loop.states())
    return True


def offset_from(expr: Any, var: str) -> int | None:
    """``expr - var`` when it is an integer constant, else None."""
    offset = symbolic.pystr_to_symbolic(f"({symbolic.symstr(expr)}) - ({var})")
    return int(offset) if offset.is_Integer else None


def ahead_of_read(read: list[Any], write: subsets.Subset | None, var: str, stride: int) -> bool:
    """Whether every element ``write`` stores at trip ``k`` or later misses the element ``read`` (its per-dimension
    indices) names at trip ``k``: in one dimension both are ``var`` plus a constant, the write's ahead of the read
    in the direction ``var`` moves by ``stride``."""
    if not isinstance(write, subsets.Range) or len(read) != len(write):
        return False
    for index, (begin, end, step) in zip(read, write.ranges, strict=True):
        offsets = [offset_from(expr, var) for expr in (index, begin, end)]
        if None in offsets:
            continue
        at, low, high = offsets
        if stride > 0 and low > at or stride < 0 and high < at:
            return True
    return False


def relays_itself(state: SDFGState, edge: MultiConnectorEdge[Memlet]) -> bool:
    """Whether ``edge`` brings a one-element container to another access node of it, as at the entry of a map whose body
    reads it through a node of its own: that stores nothing new."""
    source = state.memlet_path(edge)[0].src
    return (
        isinstance(source, nodes.AccessNode)
        and source.data == edge.dst.data
        and state.sdfg.arrays[source.data].total_size == 1
    )


def written_subsets(loop: LoopRegion) -> dict[str, list[subsets.Subset | None]]:
    """What the states of ``loop`` write, by container."""
    writes: dict[str, list[subsets.Subset | None]] = {}
    for block in loop.all_control_flow_blocks():
        if isinstance(block, SDFGState):
            for node in block.data_nodes():
                for edge in block.in_edges(node):
                    if not edge.data.is_empty() and not relays_itself(block, edge):
                        writes.setdefault(node.data, []).append(edge.data.get_dst_subset(edge, block))
    return writes


def constant_step(loop: LoopRegion) -> int:
    """The stride of ``loop`` if it is an integer constant, else 0."""
    stride = get_loop_stride(loop) if loop.loop_variable else None
    return int(stride) if stride is not None and as_basic(stride).is_Integer else 0


def writes_miss_read(loop: LoopRegion, indices: list[Any], writes: list[subsets.Subset | None], step: int) -> bool:
    """Whether no write of ``loop`` in the trip of a read at ``indices`` or in a later one stores the element read
    (:func:`ahead_of_read`): every thread may then read it itself. What wrote it, in an earlier trip or before the
    loop, was a worksharing construct, whose barrier orders it before the read."""
    return bool(step) and all(ahead_of_read(indices, write, loop.loop_variable, step) for write in writes)


def control_flow_reads_written(sdfg: SDFG, loop: LoopRegion) -> bool:
    """Whether the control flow of ``loop`` may read an element ``loop`` writes in the same trip or a later one,
    other than in a thread-private scalar of :func:`replicable_tasklets`. Every thread of a team evaluates it, and
    no barrier orders one thread's read before another thread's later write: a slow thread reads the new value
    while the others took the branch on the old one, and the threads then wait at different barriers. A write
    of an earlier trip ran inside a worksharing construct, whose barrier orders it before the read."""
    # Avoid import loop: strip_mine_interchange builds on this module
    from dace.transformation.passes.cpu_specialization.strip_mine_interchange import control_flow_reads

    writes = written_subsets(loop)
    reads = [(name, indices) for name, indices in control_flow_reads(loop) if name in writes]
    if not reads:
        return False
    step = constant_step(loop)
    private = replicable_tasklets(sdfg, loop)[1]
    return any(
        name not in private and not writes_miss_read(loop, indices, writes[name], step) for name, indices in reads
    )


def repairs_amortized(loop: LoopRegion, resolver: SymbolResolver, memo: dict[nodes.MapEntry, bool]) -> bool:
    """Whether every statement :func:`share_out_bulk_statements` repairs in ``loop`` runs in a loop that also
    runs a worksharing map, directly or in a loop nested inside it.

    A repaired statement costs a barrier each time it runs, and the team pays for that with the fork it saves
    per worksharing map. Where a loop inside ``loop`` holds repairs and no worksharing map, every one of its
    trips adds barriers and saves nothing: ``seidel_2d``'s scalar recurrence would become five barriers per
    element.

    :param loop: a loop :func:`replication_free` accepts.
    :param resolver: the one :func:`replication_free` was given.
    :param memo: likewise.
    :returns: ``True`` if no repair runs more often than the worksharing it rides on.
    """
    covered: set[int] = set()
    repaired: set[int] = set()
    for block in loop.all_control_flow_blocks():
        if not isinstance(block, SDFGState):
            continue
        top = top_level_nodes(block)
        if any(
            isinstance(n, nodes.MapEntry)
            and n.map.schedule == WORKSHARED
            and shares_real_work(n, block, resolver, memo)
            for n in top
        ):
            region = (enclosing_loops(block, loop) or [loop])[0]
            covered.add(id(region))
            while region is not loop:
                region = (enclosing_loops(region, loop) or [loop])[0]
                covered.add(id(region))
        if bulk_copies(block) or any(
            isinstance(n, nodes.Tasklet)
            or elementwise(n)
            or sequential_leaf_map(n, block)
            or small_reduction(n, block, resolver)
            for n in top
        ):
            repaired.add(id((enclosing_loops(block, loop) or [loop])[0]))
    return repaired <= covered


def forwarded_index(region: subsets.Range, source: subsets.Range, target: subsets.Range) -> subsets.Range:
    """``region`` of a copy's source, as the matching region of its target: the non-unit dimensions pair up in
    order, shifted by the difference of their begins; a unit dimension of the target keeps its begin."""
    pairs = iter(
        [
            (dim, begin)
            for dim, ((begin, _, _), size) in enumerate(zip(source.ranges, source.size(), strict=True))
            if size != 1
        ]
    )
    ranges = []
    for (begin, _, _), size in zip(target.ranges, target.size(), strict=True):
        if size == 1:
            ranges.append((begin, begin, 1))
            continue
        dim, source_begin = next(pairs)
        low, high, step = region.ranges[dim]
        ranges.append((low + begin - source_begin, high + begin - source_begin, step))
    return subsets.Range(ranges)


def forward_copies_into_exits(state: SDFGState, carried: set[str]) -> None:
    """Retarget a map's scratch plane at the array it is copied into, inside every top-level map of ``state``.

    ``for jm: { plane[:, :] = f(...); a[:, jm, :] = plane }`` -- a transient written by one inner map and
    copied whole into the enclosing map's exit -- becomes the inner map writing ``a[:, jm, :]`` directly. The
    copy covers the whole plane whatever slice of it the inner map computes, so a tile of the inner map would
    copy everyone else's columns too; without the copy the tile writes only its own.

    :param state: the state to rewrite in place.
    :param carried: containers some state reads before writing -- values that cross states, never forwarded.
    """
    scopes = state.scope_dict()
    entries = [n for n in state.nodes() if isinstance(n, nodes.MapEntry) and scopes[n] is None]
    for exit_node in [state.exit_node(entry) for entry in entries]:
        for edge in list(state.in_edges(exit_node)):
            plane = edge.src
            if not isinstance(plane, nodes.AccessNode) or edge.data.is_empty() or edge.data.wcr is not None:
                continue
            desc = plane.desc(state.sdfg)
            writers = state.in_edges(plane)
            if not desc.transient or isinstance(desc, data.View) or plane.data in carried:
                continue
            if sum(1 for n in state.data_nodes() if n.data == plane.data) != 1:
                continue
            if state.out_degree(plane) != 1 or len(writers) != 1 or not isinstance(writers[0].src, nodes.MapExit):
                continue
            source = edge.data.get_src_subset(edge, state)
            target = edge.data.get_dst_subset(edge, state)
            outgoing = [e for e in state.out_edges(exit_node) if e.src_conn == "OUT_" + edge.dst_conn[3:]]
            if source is None or target is None or len(outgoing) != 1 or writers[0].data.wcr is not None:
                continue
            if str(source) != str(subsets.Range.from_array(desc)):
                continue
            sizes = [[size for size in subset.size() if size != 1] for subset in (source, target)]
            if [str(size) for size in sizes[0]] != [str(size) for size in sizes[1]]:
                continue
            destination = outgoing[0].data.data
            inner_exit = writers[0].src
            for inner in state.memlet_tree(writers[0]).traverse_children(include_self=True):
                memlet = inner.edge.data
                memlet.subset = forwarded_index(memlet.subset, source, target)
                memlet.data = destination
            state.remove_edge(writers[0])
            state.remove_edge(edge)
            state.remove_node(plane)
            state.add_edge(
                inner_exit, writers[0].src_conn, exit_node, edge.dst_conn, Memlet(data=destination, subset=target)
            )
            if not any(n.data == plane.data for st in state.sdfg.states() for n in st.data_nodes()):
                state.sdfg.remove_data(plane.data, validate=False)


def share_out_bulk_statements(sdfg: SDFG, loop: LoopRegion) -> None:
    """Turn every bulk copy, elementwise library node and sequential leaf map at the top level of
    ``loop``'s states into a ``CPU_Multicore`` map over the elements it writes, and split the views the
    loop shares with the rest of ``sdfg`` (:func:`split_shared_views`).

    A scratch plane copied whole into its map's exit is replaced by the array it is copied into
    (:func:`forward_copies_into_exits`), which keeps every map of the body on the elements it writes. The bulk
    statements of a nested SDFG under a worksharing map become sequential maps
    (:func:`sequential_bulk_statements`).

    :param sdfg: the SDFG owning ``loop``.
    :param loop: a loop :func:`replication_free` accepts.
    """
    split_shared_views(sdfg, loop)
    carried = {name for state in sdfg.states() for name in upward_exposed_reads(state)}
    for block in loop.all_control_flow_blocks():
        if not isinstance(block, SDFGState):
            continue
        forward_copies_into_exits(block, carried)
        for edge in bulk_copies(block):
            if element_copy(edge, block):
                copy_as_assignment(edge, block)
                continue
            entry, _ = memlet_utils.memlet_to_map(edge, block, block.sdfg)
            entry.map.schedule = WORKSHARED
        for node in [n for n in top_level_nodes(block) if elementwise(n)]:
            # The outermost map of the expansion is shared out; a map nested in it runs on that thread
            for entry in expand_in_place(node, block):
                entry.map.schedule = WORKSHARED if block.entry_node(entry) is None else dtypes.ScheduleType.Sequential
        for node in [n for n in top_level_nodes(block) if sequential_leaf_map(n, block)]:
            privatize_scratch(node, block)
            node.map.schedule = WORKSHARED
            node.specialization_hint = without_sequential_note(node.specialization_hint)
        for entry in [n for n in top_level_nodes(block) if isinstance(n, nodes.MapEntry)]:
            if entry.map.schedule == WORKSHARED:
                for node in block.scope_subgraph(entry).nodes():
                    if isinstance(node, nodes.NestedSDFG) and node.sdfg is not None:
                        sequential_bulk_statements(node.sdfg)


def sequential_bulk_statements(sdfg: SDFG) -> None:
    """Turn every bulk copy and elementwise library node at the top level of ``sdfg``'s states into a
    ``Sequential`` map over the elements it writes.

    ``sdfg`` is the body of a worksharing map, so its statements run on one thread already and the repair of
    :func:`share_out_bulk_statements` is not needed for (H). It puts every statement of the body in a map
    nest, which is what a tile narrows: CLOUDSC's monolith runs each species loop's plane updates as copies
    and ``np.where`` nodes in such a body. The views that fed those nodes' operands are composed into the
    arrays they view once the nodes are gone, so every access names its array.

    :param sdfg: the nested SDFG to rewrite in place, not its own nests.
    """
    expanded = False
    for state in sdfg.states():
        for edge in [e for e in bulk_copies(state) if shares_out_as_a_map(e, state)]:
            entry, _ = memlet_utils.memlet_to_map(edge, state, sdfg)
            entry.map.schedule = dtypes.ScheduleType.Sequential
        for node in [n for n in top_level_nodes(state) if elementwise(n)]:
            expanded = True
            for entry in expand_in_place(node, state):
                entry.map.schedule = dtypes.ScheduleType.Sequential
    if expanded:
        RemoveViews().apply_pass(sdfg, {})


def loop_local_transients(sdfg: SDFG, loop: LoopRegion) -> set[str]:
    """The transients outlining ``loop`` would move into the nest rather than pass as a connector.

    Mirrors the ``unique_set`` rule of :func:`~dace.transformation.helpers.nest_sdfg_subgraph`: a
    transient read or written inside the loop that no block, and no interstate edge, outside it
    observes.

    :param sdfg: the SDFG holding ``loop``.
    :param loop: the loop region about to be outlined.
    :returns: the names of the transients that would move inside.
    """
    inside_blocks = {id(loop)} | {id(b) for b in loop.all_control_flow_blocks()}
    inside_names: set[str] = set()
    outside_names: set[str] = set()
    for block in sdfg.all_control_flow_blocks():
        target = inside_names if id(block) in inside_blocks else outside_names
        if isinstance(block, SDFGState):
            target.update(n.data for n in block.data_nodes())
        elif isinstance(block, ConditionalBlock):
            for cond, _ in block.branches:
                if cond is not None:
                    target.update(cond.get_free_symbols())
        elif isinstance(block, LoopRegion):
            target.update(block.loop_condition.get_free_symbols())
    for edge in sdfg.all_interstate_edges():
        if id(edge.src) not in inside_blocks or id(edge.dst) not in inside_blocks:
            outside_names.update(edge.data.free_symbols)
    return {n for n in inside_names - outside_names if n in sdfg.arrays and sdfg.arrays[n].transient}


def top_level_loop_locals(sdfg: SDFG, loop: LoopRegion) -> set[str]:
    """The loop-local transients with an access node at the top level of one of ``loop``'s states and a
    lifetime that is not shared already: what outlining would privatize although it can carry a value
    from one map scope to another. Views are not among them: they alias storage and hold none.

    :param sdfg: the SDFG holding ``loop``.
    :param loop: the loop region about to be outlined.
    :returns: their names.
    """
    privatized = loop_local_transients(sdfg, loop)
    return {
        node.data
        for block in loop.all_control_flow_blocks()
        if isinstance(block, SDFGState)
        for node in top_level_nodes(block)
        if isinstance(node, nodes.AccessNode)
        and node.data in privatized
        and sdfg.arrays[node.data].lifetime not in SHARED_LIFETIMES
        and not isinstance(sdfg.arrays[node.data], data.View)
    }


def replicable_tasklets(sdfg: SDFG, loop: LoopRegion) -> tuple[set[nodes.Tasklet], set[str]]:
    """The top-level tasklets of ``loop`` every thread may run itself, and the scalars they write, which then become
    thread-private: no barrier instead of a one-iteration ``omp for`` each.

    A scalar qualifies when it is a loop-local transient of one element that only top-level tasklets of ``loop``
    write; a tasklet qualifies when it has no side effects, writes only such scalars, and reads only them, data
    nothing in ``loop`` writes, or one element that no write of the same or a later trip stores
    (:func:`writes_miss_read`; another read of written data could see a neighbour thread's next write, with no barrier
    between). Iterated to a fixpoint: a refused writer makes its scalar shared, and so its readers refused.

    :returns: the tasklets and the scalar names.
    """
    locals_ = loop_local_transients(sdfg, loop)
    written, step = written_subsets(loop), constant_step(loop)
    writers: dict[str, list[nodes.Node]] = {}
    tasklets: list[tuple[SDFGState, nodes.Tasklet]] = []
    top: set[nodes.Node] = set()
    for block in loop.all_control_flow_blocks():
        if not isinstance(block, SDFGState):
            continue
        level = top_level_nodes(block)
        top.update(level)
        tasklets += [(block, n) for n in level if isinstance(n, nodes.Tasklet)]
        for node in block.data_nodes():
            for edge in block.in_edges(node):
                if not edge.data.is_empty() and not relays_itself(block, edge):
                    writers.setdefault(node.data, []).append(edge.src)
    scalars = {
        name
        for name in locals_
        if sdfg.arrays[name].total_size == 1
        and sdfg.arrays[name].lifetime not in SHARED_LIFETIMES
        and not isinstance(sdfg.arrays[name], data.View)
        and all(isinstance(w, nodes.Tasklet) and w in top for w in writers.get(name, []))
    }

    def shared_read(state: SDFGState, edge: MultiConnectorEdge[Memlet]) -> bool:
        """Whether a thread may find a value in ``edge``'s data that another thread stored too early."""
        name, subset = edge.data.data, edge.data.get_src_subset(edge, state)
        if name not in written or name in scalars:
            return False
        if not isinstance(subset, subsets.Range) or subset.num_elements() != 1:
            return True
        return not writes_miss_read(loop, subset.min_element(), written[name], step)

    chosen = {t for _, t in tasklets}
    changed = True
    while changed:
        changed = False
        for state, tasklet in tasklets:
            if tasklet not in chosen:
                continue
            outs = [e.data.data for e in state.out_edges(tasklet) if not e.data.is_empty()]
            ins = [e for e in state.in_edges(tasklet) if not e.data.is_empty()]
            if (
                tasklet.has_side_effects(sdfg)
                or not all(name in scalars for name in outs)
                or any(shared_read(state, edge) for edge in ins)
            ):
                chosen.discard(tasklet)
                scalars -= set(outs)
                changed = True
    return chosen, scalars


def loop_defined_symbols(loop: LoopRegion) -> set[str]:
    """The symbols ``loop`` defines: its iterators and those of the loops inside it, and every symbol an
    interstate edge inside it assigns. None of them has a value before the loop runs.

    :param loop: the loop region.
    :returns: the names.
    """
    defined = {b.loop_variable for b in [loop, *loop.all_control_flow_blocks()] if isinstance(b, LoopRegion)}
    for edge in loop.all_interstate_edges(recursive=True):
        defined.update(edge.data.assignments)
    return defined


def outlinable(sdfg: SDFG, loop: LoopRegion) -> bool:
    """Whether ``loop`` can be outlined with :func:`top_level_loop_locals` kept outside the nest.

    A container crossing the nest boundary -- one the rest of ``sdfg`` uses, or a transient kept outside
    -- cannot have an extent naming a symbol the loop defines (its iterators, the symbols its interstate
    edges assign): the nest would need that symbol from its caller before the loop has assigned it.
    Views the loop shares with the rest of the SDFG are not a reason to refuse: :func:`split_shared_views`
    gives them a descriptor of their own.

    :param sdfg: the SDFG holding ``loop``.
    :param loop: the loop region about to be outlined.
    :returns: ``True`` if outlining keeps the SDFG valid.
    """
    defined = loop_defined_symbols(loop)
    private = loop_local_transients(sdfg, loop) - top_level_loop_locals(sdfg, loop)
    used = {n.data for b in loop.all_control_flow_blocks() if isinstance(b, SDFGState) for n in b.data_nodes()}
    return not any(
        {str(s) for s in sdfg.arrays[name].free_symbols} & defined
        for name in used - private
        if not isinstance(sdfg.arrays[name], data.View)
    )


def scope_iterations(
    entry: nodes.MapEntry,
    state: SDFGState,
    children: dict[nodes.Node | None, list[nodes.Node]],
    around: list[tuple[str, Any, Any]],
    facts: symbolic.Facts,
) -> symbolic.SymbolicType | None:
    """An upper bound of the iterations ``entry``'s map runs, times the work its body does per iteration: what the maps
    in it run (QE addusxx_g shares out its atoms with a whole G-vector loop in each), or the most elements a library
    node or tasklet of it reads at once (trmm's dot over a column slice is a tasklet of M elements, not one). An extent
    that reads a parameter of ``around``, the ranges of the enclosing maps from the inside out, counts with its largest
    value (``0:1000`` rows of ``i:N`` are 1000 * N). ``None`` if no bound is known."""
    own = [(param, begin, end) for param, (begin, end, _) in zip(entry.map.params, entry.map.range.ndrange())]
    ranges = own[::-1] + around

    def largest(value: Any) -> symbolic.SymbolicType | None:
        return value_interval(symbolic.pystr_to_symbolic(value), ranges, facts)[1]

    inside = children.get(entry, [])
    maps = [scope_iterations(n, state, children, ranges, facts) for n in inside if isinstance(n, nodes.MapEntry)]
    reads = [
        largest(edge.data.volume)
        for node in inside
        if isinstance(node, (nodes.LibraryNode, nodes.Tasklet))
        for edge in state.in_edges(node)
    ]
    count = largest(entry.map.range.num_elements())
    if count is None or None in maps or None in reads:
        return None
    body = [sympy.Add(*maps)] if maps else []
    body += [sympy.Max(1, elements) for elements in reads]
    return count * sympy.Max(*body) if body else count


def nested_library_call(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Whether a nested SDFG in ``entry``'s scope holds a library node."""
    return any(
        isinstance(inner, nodes.LibraryNode)
        for node in state.scope_subgraph(entry, include_entry=False, include_exit=False).nodes()
        if isinstance(node, nodes.NestedSDFG)
        for inner, _ in node.sdfg.all_nodes_recursive()
    )


def calls_unknown_function(tasklet: nodes.Tasklet) -> bool:
    """Whether one run of ``tasklet`` may be any amount of work: it is not Python code, loops, or calls a function whose
    cost is not known."""
    if tasklet.language != dtypes.Language.Python:
        return True
    for node in (inner for statement in tasklet.code.code for inner in ast.walk(statement)):
        if isinstance(node, (ast.For, ast.While, ast.comprehension)):
            return True
        if isinstance(node, ast.Call):
            name = astutils.unparse(node.func)
            if call_cost(name) is None and name not in KNOWN_FUNCTIONS:
                return True
    return False


def iterations_are_cheap(loop: LoopRegion) -> bool:
    """Whether an iteration that :func:`shared_work` counts is a few statements in every worksharing map of ``loop``. A
    library node, a loop, a map in a nested SDFG or a call of unknown cost may hold any work: few iterations then do
    not mean little work."""
    for state in (block for block in loop.all_control_flow_blocks() if isinstance(block, SDFGState)):
        for entry in top_level_nodes(state):
            if not isinstance(entry, nodes.MapEntry) or entry.map.schedule != WORKSHARED:
                continue
            for node in state.scope_subgraph(entry, include_entry=False, include_exit=False).nodes():
                nest = node.sdfg if isinstance(node, nodes.NestedSDFG) else None
                if nest is not None and any(isinstance(r, LoopRegion) for r in nest.all_control_flow_regions(True)):
                    return False
                body = [node] if nest is None else [inner for inner, _ in nest.all_nodes_recursive()]
                for inner in body:
                    if (
                        isinstance(inner, nodes.LibraryNode)
                        or (nest is not None and isinstance(inner, nodes.EntryNode))
                        or (isinstance(inner, nodes.Tasklet) and calls_unknown_function(inner))
                    ):
                        return False
    return True


def shared_work(loop: LoopRegion) -> symbolic.SymbolicType | None:
    """An upper bound of the iterations a worksharing map at the top level of ``loop``'s states shares out in one
    execution, in symbols defined ahead of ``loop``. ``None`` if :func:`scope_iterations` knows no bound, if an extent
    reads a loop variable or a symbol the nest assigns (a wavefront's rows are longest in the middle of its range, so neither end bounds them), or a name that is not a
    symbol of ``loop``'s SDFG, or if a nested SDFG in a map's body does work the count does not see (vexx_k's band
    loop: 33 iterations, each with FFTs over the whole grid), or if no map in ``loop`` shares anything out."""
    work = sympy.Integer(0)
    resolver = SymbolResolver()
    for block in loop.all_control_flow_blocks():
        if isinstance(block, SDFGState):
            children = block.scope_children()
            for node in top_level_nodes(block):
                if isinstance(node, nodes.MapEntry) and node.map.schedule == WORKSHARED:
                    facts = resolver.facts_at(block, node)
                    if nested_library_call(block, node) or nested_loop_work(block, node, facts):
                        return None
                    iterations = scope_iterations(node, block, children, [], facts)
                    if iterations is None:
                        return None
                    work = sympy.Max(work, iterations)
    if work == 0:
        return None  # strip-mined: the tile loop to come around ``loop`` shares the work out
    inside = {name for edge in loop.all_interstate_edges() for name in edge.data.assignments}
    inside |= {b.loop_variable for b in (loop, *loop.all_control_flow_blocks()) if isinstance(b, LoopRegion)}
    if any(str(s) in inside for s in work.free_symbols):
        return None
    # The team size is written where the region opens, in ``loop``'s SDFG: every name must be a symbol there, not a
    # container that happens to share the name of a symbol a nested body reads.
    sdfg = loop.sdfg
    if any(str(s) in sdfg.arrays or str(s) not in sdfg.symbols for s in work.free_symbols):
        return None
    return work


def outline(loop: LoopRegion, sdfg: SDFG, keep_outside: set[str]) -> None:
    """Nest ``loop`` into a nested SDFG wrapped in a one-iteration ``CPU_Persistent`` map.

    :param loop: the loop region to outline.
    :param sdfg: the SDFG owning ``loop``.
    :param keep_outside: transients that stay in ``sdfg``, allocated before the region opens.
    """
    work, cheap = shared_work(loop), iterations_are_cheap(loop)
    # ``loop`` may not be a node of ``sdfg`` when nested -- use ``loop.parent_graph`` instead.
    state = xfh.nest_sdfg_subgraph(sdfg, SubgraphView(loop.parent_graph, [loop]), start=loop, keep_outside=keep_outside)
    nsdfg = next(n for n in state.nodes() if isinstance(n, nodes.NestedSDFG))
    # The outlining maps every symbol of ``sdfg`` into the nest. One that a LATER loop assigns then reads
    # as used before that loop runs -- a free symbol of ``sdfg`` -- and outlining that loop in turn
    # exports it back out through a ``symbolic_output`` state. Only what the nest reads crosses.
    # ``used_symbols(all_symbols=False)``, not ``free_symbols``: the nest DECLARES every symbol of ``sdfg``, and
    # ``free_symbols`` counts a declared symbol as read, so it kept every mapping -- including a symbol assigned
    # only after the loop or on another branch (warpx's per-geometry ``dil_index_3``), which the parent then read
    # where it has no value.
    read_inside = {str(name) for name in nsdfg.sdfg.used_symbols(all_symbols=False)}
    # A connector's descriptor is checked against the outside one through the mapping, accessed inside or not.
    read_inside |= {
        str(name) for desc in nsdfg.sdfg.arrays.values() if not desc.transient for name in desc.free_symbols
    }
    assigned_inside = {name for edge in nsdfg.sdfg.all_interstate_edges() for name in edge.data.assignments}
    for name in [name for name in nsdfg.symbol_mapping if name not in read_inside]:
        del nsdfg.symbol_mapping[name]
        if name not in assigned_inside and name in nsdfg.sdfg.symbols:
            nsdfg.sdfg.remove_symbol(name)
    # Every thread runs the nest: one of them writes the exit values the parent reads after the loop
    for block in nsdfg.sdfg.nodes():
        if isinstance(block, SDFGState):
            for node in top_level_nodes(block):
                if isinstance(node, nodes.Tasklet):
                    wrap_code_node_in_unit_map(block, node, WORKSHARED, "_single")
    for block in nsdfg.sdfg.states():
        for node in top_level_nodes(block):
            entry = nested_team(node)
            if entry is not None:
                join_team(entry, node.sdfg.nodes()[0])
                lift_team_shared(node, block, nsdfg, state)
    team, _ = wrap_code_node_in_unit_map(state, nsdfg, dtypes.ScheduleType.CPU_Persistent, "_team")
    if work is not None and reopened_among_others(state, nsdfg):
        if cheap:
            give_team(team.map, work, PARALLEL_MIN_WORK_PER_THREAD + 1, SymbolResolver().facts_at(state))
    elif work is not None:
        team.map.omp_team_work = work / sympy.Integer(PARALLEL_MIN_WORK_PER_THREAD)


def run_without_team(loop: LoopRegion) -> bool:
    """Make the shared maps of ``loop`` sequential if they provably never share out more than one thread's work.

    :returns: Whether they are; else ``loop`` is unchanged."""
    work = shared_work(loop)
    facts = SymbolResolver().facts_at(loop)
    if work is None or not symbolic.provably_le(work, PARALLEL_MIN_WORK_PER_THREAD, facts):
        return False
    if not iterations_are_cheap(loop):
        return False
    states = [block for block in loop.all_control_flow_blocks() if isinstance(block, SDFGState)]
    # A team that would join this one has maps ``shared_work`` does not count
    if any(nested_team(node) is not None for state in states for node in top_level_nodes(state)):
        return False
    for state in states:
        for node in top_level_nodes(state):
            if isinstance(node, nodes.MapEntry) and node.map.schedule == WORKSHARED:
                note_sequential(state, node, SMALL_REASON.format(count=work))
    return True


def reopened_among_others(state: SDFGState, nsdfg: nodes.NestedSDFG) -> bool:
    """Whether a loop around the team of ``nsdfg`` in ``state`` runs other parallel maps too. libgomp keeps its threads
    between two regions of one size, and through a region of one thread. A smaller team ends the threads it leaves out,
    and the next region of all threads starts them again, on every trip."""
    around = enclosing_loops(state, across_nested=True)
    if not around:
        return False
    inside = {id(node) for node, unused_parent in nsdfg.sdfg.all_nodes_recursive()}
    return any(
        isinstance(node, nodes.MapEntry)
        and node.map.schedule in (dtypes.ScheduleType.CPU_Multicore, dtypes.ScheduleType.CPU_Persistent)
        and node.map is not state.entry_node(nsdfg).map
        and id(node) not in inside
        for node, unused_parent in around[-1].all_nodes_recursive()
    )


def distribute_over_components(loop: LoopRegion) -> list[LoopRegion] | None:
    """Distribute a loop the hoist refused over its independent block groups, in body order.

    Canonicalization fuses freely; distributing along groups that share no written container is always legal, so a
    statement the hoist cannot take (a library node, a loop of scalar statements) is split off instead of keeping
    the whole loop sequential. Blocks that access no data ride with the group before them.

    :returns: The loops replacing ``loop``, or ``None`` if it has fewer than two independent groups.
    """
    groups = independent_block_groups(loop)
    if groups is None:
        return None
    merged: list[list] = []
    for group in groups:
        if merged and not any(any(block_rw(b)) for b in group):
            merged[-1].extend(group)
        else:
            merged.append(group)
    if len(merged) < 2:
        return None
    parent = loop.parent_graph
    before = set(parent.nodes())
    LoopFission._fission_blocks(loop, merged)
    return [b for b in parent.nodes() if b not in before and isinstance(b, LoopRegion)]


@properties.make_properties
class HoistParallelRegion(ppl.Pass):
    """Wrap a sequential loop over parallel maps in one persistent OpenMP team."""

    CATEGORY: str = "Device Specialization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.States | ppl.Modifies.Nodes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> set[type[ppl.Pass] | ppl.Pass]:
        return set()

    def apply_pass(self, sdfg: SDFG, _pipeline_results: dict[str, Any]) -> int | None:
        """Hoist the OpenMP team out of every loop that qualifies.

        :param sdfg: the SDFG to specialize, in place.
        :param _pipeline_results: unused.
        :returns: how many loops were hoisted, or ``None`` if the SDFG is unchanged.
        """
        self.hoisted = 0
        self.modified = narrow_whole_fills(sdfg) > 0
        # Outlining moves whole states into a new SDFG through ``add_node``, which re-homes every nested
        # SDFG that travelled with them.
        self.visit_sdfg(sdfg)
        return self.hoisted if self.hoisted or self.modified else None

    def visit_sdfg(self, sdfg: SDFG) -> None:
        """Walk one SDFG known to sit outside every map scope.

        :param sdfg: the SDFG (root or nested) to walk.
        """
        self.visit_region(sdfg, sdfg)

    def visit_region(self, region: AbstractControlFlowRegion, sdfg: SDFG) -> None:
        """Hoist the OUTERMOST qualifying loop of each chain in ``region``, then descend.

        Outermost, because one region around the whole nest costs one fork where a region around an
        inner loop costs one per trip of the outer one. A loop satisfying (H) that can be outlined has
        its bulk statements shared out on the spot. The team hoist takes every such loop; a subclass whose
        :meth:`hoistable` refuses after the share-out leaves the repairs, each a ``parallel for`` per trip, and
        does not count them as a change.

        :param region: the control-flow region to walk.
        :param sdfg: the SDFG owning ``region``.
        """
        for block in list(region.nodes()):
            if isinstance(block, LoopRegion):
                if self.try_hoist(block, sdfg):
                    continue
                parts = distribute_over_components(block)
                if parts is not None:
                    self.modified = True
                    for part in parts:
                        if not self.try_hoist(part, sdfg):
                            self.visit_region(part, sdfg)
                    continue
            if isinstance(block, AbstractControlFlowRegion):
                self.visit_region(block, sdfg)
            elif isinstance(block, SDFGState):
                for node in block.nodes():
                    if isinstance(node, nodes.NestedSDFG) and node.sdfg is not None and block.entry_node(node) is None:
                        self.visit_sdfg(node.sdfg)

    def try_hoist(self, loop: LoopRegion, sdfg: SDFG) -> bool:
        """Hoist ``loop`` if it satisfies (H), is amortized, outlinable and :meth:`hoistable`.

        :returns: Whether ``loop`` was hoisted.
        """
        # One resolver and verdict memo per candidate: both checks run before anything is rewritten.
        resolver, memo = SymbolResolver(), {}
        if not replication_free(loop, resolver, memo) and unfold_maps_over_teams(loop):
            resolver, memo = SymbolResolver(), {}
        if not (
            replication_free(loop, resolver, memo)
            and repairs_amortized(loop, resolver, memo)
            and outlinable(sdfg, loop)
            and self.control_flow_agrees(loop, sdfg)
        ):
            return False
        share_out_bulk_statements(sdfg, loop)
        if not self.hoistable(loop, sdfg):
            return False
        self.hoist(loop, sdfg)
        self.hoisted += 1
        return True

    def control_flow_agrees(self, loop: LoopRegion, sdfg: SDFG) -> bool:
        """Whether every thread of the team takes the same branches and trip count in ``loop``: no control flow
        reads what the loop writes (:func:`control_flow_reads_written`).

        :param loop: the candidate loop region.
        :param sdfg: the SDFG owning ``loop``.
        :returns: ``True`` if the hoist keeps the threads in step.
        """
        return not control_flow_reads_written(sdfg, loop)

    def hoistable(self, loop: LoopRegion, sdfg: SDFG) -> bool:
        """Whether this pass rewrites the replication-free, shared-out ``loop``: always, for the team.

        :param loop: the candidate loop region.
        :param sdfg: the SDFG owning ``loop``.
        :returns: ``True``.
        """
        return True

    def hoist(self, loop: LoopRegion, sdfg: SDFG) -> None:
        """Outline ``loop`` and put the nest inside a one-iteration ``CPU_Persistent`` map.

        :param loop: the loop region to wrap; must satisfy :meth:`hoistable`.
        :param sdfg: the SDFG owning ``loop``.
        """
        if run_without_team(loop):
            return
        replicated, private = replicable_tasklets(sdfg, loop)
        resolver = SymbolResolver()
        for block in loop.all_control_flow_blocks():
            if isinstance(block, SDFGState):
                for node in top_level_nodes(block):
                    # A statement outside a worksharing construct would run once per THREAD. One
                    # iteration of ``omp for`` runs it once, on one thread, with the barrier kept.
                    if isinstance(node, nodes.Tasklet) and node not in replicated:
                        wrap_code_node_in_unit_map(block, node, WORKSHARED, "_single")
                    elif small_reduction(node, block, resolver):
                        # Inside the ``omp for`` it must not open a team of its own
                        node.schedule = dtypes.ScheduleType.Sequential
                        wrap_code_node_in_unit_map(block, node, WORKSHARED, "_single")
        outline(loop, sdfg, top_level_loop_locals(sdfg, loop) - private)
