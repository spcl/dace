# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""End-to-end pass: detect scatter loops, guard their index arrays, parallelize.

A *scatter loop* is a ``LoopRegion`` writing a non-transient array at an index of the
form ``arr[idx[f(i)]]`` -- the write slot is data-dependent through an index array
``idx`` read at a function of the loop variable. ``LoopToMap`` refuses such loops by
default (two iterations may write the same slot); the user's contract is that ``idx``
is a permutation (no duplicates -> no write-write race), and ``LoopToMap``'s
``permissive`` mode lifts the loop under that assumption.

This pass operationalises that contract end-to-end: detect every scatter loop (an
interstate-bound index ``sym := idx[f(i)]``, an inline subscript ``idx[f(i)]`` in a
write subset, or a nested-SDFG write tracing back to an integer array read at
``[f(i)]``); guard each ``idx`` via
:func:`~dace.transformation.passes.scatter_conflict_guard.insert_scatter_guard`;
then lift with ``LoopToMap`` in ``permissive`` mode.

A write whose slot takes MORE THAN ONE index (``out[xi[j], yi[j]]``) is keyed across
all of its dimensions instead (see :func:`joint_scatter_writes_for_loop`): per-array
guards would ask each index to be a permutation on its own, stronger than the loop
needs. An indirect write carrying a WCR is skipped: an accumulation is correct under
colliding indices, so demanding a permutation of it would serialize inputs the map
computes correctly.

The ordering is intentional: guards are emitted *before* permissive lifts, so a
collision runs the original loop instead of the map.
"""

import ast
import copy
import dataclasses
from collections.abc import Iterable
from typing import Any, NamedTuple

import sympy

import dace
from dace import SDFG, SDFGState, data, dtypes, properties, subsets, symbolic
from dace import memlet as mm
from dace.frontend.python import astutils
from dace.libraries.sort.nodes.helpers import is_integer_dtype
from dace.optionals import required
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.propagation import propagate_memlets_sdfg
from dace.sdfg.sdfg import memoize_facts
from dace.sdfg.state import (
    BreakBlock,
    ConditionalBlock,
    ContinueBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    ReturnBlock,
    is_read,
    is_written,
)
from dace.sdfg.symbol_repo import interstate_bound_names
from dace.symbolic import as_expr
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation as xf
from dace.transformation.dataflow.wcr_conversion import read_only_outward
from dace.transformation.helpers import get_parent_map_and_loop_scopes
from dace.transformation.interstate.loop_to_map import Refusal, connector_shift, stores_may_meet
from dace.transformation.passes.analysis import array_facts, loop_analysis
from dace.transformation.passes.canonicalize.dependences import copied_side
from dace.transformation.passes.canonicalize.guard_values import loop_guard_values
from dace.transformation.passes.iteration_domain import executed_trip_count
from dace.transformation.passes.loop_specialization import (
    SCATTER_FALLBACK_PIN,
    label_arms,
    own_local_transients,
    version_block,
)
from dace.transformation.passes.parallelization.parallelize_loops import ProbeSession, parallelize_loop, probes_of
from dace.transformation.passes.scalar_fission import edge_subset
from dace.transformation.passes.scatter_conflict_guard import (
    EVERY_VALUE,
    ScatterIndexSlice,
    build_guard_states,
    guard_region,
    guard_window,
    index_definitions,
    insert_row_injective_guard,
    insert_scatter_guard,
    scatter_index_reach,
    scatter_index_window,
    split_definitions_from_readers,
    value_is_injective_affine,
)
from dace.transformation.passes.vectorization.utils.map_predicates import NO_VECTORIZE_MARKER

#: The name of the value loaded from the index array in a slot expression.
SLOT_VALUE = "scatter_slot_value"


@properties.make_properties
@xf.explicit_cf_compatible
class ScatterToGuardedMaps(ppl.Pass):
    """Detect scatter loops, insert per-array runtime guards, then permissively lift to maps.

    The guard emits the sort and duplicate-count steps, and the scatter loop is wrapped in a ``ConditionalBlock`` keyed
    on the duplicate-count symbol. The ``True`` branch keeps a deep copy of the original sequential ``LoopRegion``; the
    ``False`` branch holds the parallel Map. A collision found at runtime runs the sequential branch.

    Idempotence: a guarded loop is a map in one arm and pinned in the other, so a second run finds no scatter
    loop to guard. A new loop that scatters through a window already checked reads the count of that check.

    On the GPU, a loop whose check could only run inside a map stays sequential: in a kernel the check compares every
    pair of indices on one thread.
    """

    CATEGORY: str = "Optimization Preparation"

    target = properties.Property(dtype=str, default="cpu", choices=["cpu", "gpu"], desc="The device the maps run on")

    def __init__(self, target: str = "cpu"):
        super().__init__()
        self.target = target

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, _modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self):
        return set()

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Run the full pipeline. Returns the number of distinct ``idx`` arrays guarded,
        or ``None`` if no scatter loop was found. The probes are the ones the pipeline's units share
        (:func:`probes_of`); what a guard changes is forgotten there.
        """
        session = probes_of(pipeline_results)
        guarded = self.guard(sdfg, session)
        if guarded:
            session.forget(sdfg)
        return guarded

    def guard(self, sdfg: SDFG, session: ProbeSession) -> int | None:
        """Guard and lift the scatter loops of ``sdfg`` the probes of ``session`` find refused on their writes."""
        scatter_loops, idx_arrays, sliced_guards, joint_writes = detect_scatter_loops_and_idx_arrays(sdfg)
        # The probes only read the graph, so they share its facts and one probe session
        with memoize_facts(sdfg):
            scatter_loops = [
                loop
                for loop in scatter_loops
                if not writes_own_index(loop, owning_sdfg(sdfg, loop))
                and needs_contract(sdfg, loop, joint_writes, session)
            ]
        if self.target == "gpu":
            keyed = {id(write[0]) for write in joint_writes}
            scatter_loops = [loop for loop in scatter_loops if id(loop) in keyed or not checked_in_a_map(sdfg, loop)]
        kept = set(map(id, scatter_loops))
        sliced_guards = [g for g in sliced_guards if id(g[0]) in kept]
        joint_writes = [w for w in joint_writes if id(w[0]) in kept]
        idx_arrays = {
            name
            for loop in scatter_loops
            for name, (_targets, window) in _scatter_idx_targets_for_loop(loop, owning_sdfg(sdfg, loop)).items()
            if window is None
        } & idx_arrays

        # A multi-dimensional indirect write is keyed across ALL of its dimensions and guarded on
        # that key, right before its own loop -- the key is recomputed whenever the loop is
        # re-entered, so it cannot be hoisted to the key array's definition the way a written-once
        # index array can. Emitted first so the count symbols exist for the dispatcher below.
        joint_dup_syms: dict = {}
        joint_anchors: dict[int, ControlFlowBlock] = {}
        guarded_joint_writes: dict[int, list] = {}
        for loop, write in joint_writes:
            # The key array and the guard states belong to the sdfg named by the write's plan --
            # the loop's own owner normally, and the region above it when that owner is a trivial
            # map wrapper. Putting them anywhere else leaves the fill state naming a descriptor its
            # own sdfg does not have ("Data descriptor _scatter_joint_key_... not defined in SDFG"
            # -- npbench mandelbrot2 under the canonicalize+vectorize pipeline).
            plan = joint_guard_plan(sdfg, loop, write)
            trap_sym = guard_joint_scatter_write(sdfg, loop, write)
            if trap_sym is not None:
                joint_dup_syms.setdefault(id(loop), []).append(trap_sym)
                guarded_joint_writes.setdefault(id(loop), []).append((loop, write))
                if plan is not None and plan.map_dims:
                    # The count is bound where the guard was hoisted to, so the dispatch goes there too.
                    joint_anchors[id(loop)] = plan.anchor

        # A whole copy of one row of a two-dimensional input nothing writes (qe_cegterg's ``gmap = nlk[k, :npw]``)
        # is injective when every row of that input is: checked once at the entry, O(rows * cols), not per copy.
        row_guarded: dict[tuple[int, str], str] = {}
        row_copies: dict[tuple[int, str], str] = {}
        row_lowest: dict[str, list[symbolic.SymbolicType]] = {}
        row_reach: dict[str, list[symbolic.SymbolicType]] = {}
        for loop in scatter_loops:
            if owning_sdfg(sdfg, loop) is not sdfg:
                continue
            for idx_name in sorted(_scatter_idx_arrays_for_loop(loop, sdfg) & idx_arrays):
                source = row_guard_source(sdfg, loop, idx_name)
                if source is not None:
                    row_copies[(id(loop), idx_name)] = source
                    row_lowest.setdefault(source, []).append(scatter_index_window(sdfg, idx_name)[0])
                    row_reach.setdefault(source, []).append(scatter_index_reach(sdfg, idx_name))
        # One check per source, counting from the lowest slot of any of its copies
        for key, source in row_copies.items():
            reach = 0 if 0 in row_reach[source] else sympy.Max(*row_reach[source])
            row_guarded[key] = insert_row_injective_guard(sdfg, source, sympy.Min(*row_lowest[source]), reach)

        # An index array rewritten inside a loop that also encloses its scatter is checked right
        # before that scatter, on the window it reads: a guard hoisted to the definition would run
        # once, after the enclosing loop, on a stale array (nfa_frontier). With the scatter inside a
        # map, the check runs once before the state holding the map (qe_cegterg's band map).
        # A loop with an index array that is written on every path to no such place stays sequential.
        placed: list[tuple[LoopRegion, str, IndexSite | None]] = []
        for loop in scatter_loops:
            owner_sdfg = owning_sdfg(sdfg, loop)
            for idx_name, (targets, window) in _scatter_idx_targets_for_loop(loop, owner_sdfg, window_1d=True).items():
                if idx_name in idx_arrays and (id(loop), idx_name) not in row_guarded:
                    placed.append((loop, idx_name, index_site(sdfg, loop, idx_name, window, targets)))
        for loop, idx_name, index_slice in sliced_guards:
            placed.append((loop, idx_name, index_site(sdfg, loop, idx_name, index_slice)))
        uncheckable = {id(loop) for loop, idx_name, site in placed if site is None}
        scatter_loops = [loop for loop in scatter_loops if id(loop) not in uncheckable]
        sites = {(id(loop), idx_name): site for loop, idx_name, site in placed if id(loop) not in uncheckable}
        rebuilt_guards = [
            (loop, idx_name, site)
            for loop, idx_name, site in placed
            if site is not None and site.anchor is not None and id(loop) not in uncheckable
        ]
        sliced = {(id(loop), idx_name) for loop, idx_name, index_slice in sliced_guards}
        hoisted_names = {
            idx_name
            for (loop, idx_name), site in sites.items()
            if site.anchor is None and (loop, idx_name) not in sliced
        }

        # Track each idx_array's duplicate-count symbol so the else-branch
        # dispatcher knows which symbol to gate on per scatter loop.
        dup_count_syms: dict = {}
        # Index arrays that need no count: proven distinct at compile time
        distinct: set[str] = set()
        for idx_name in sorted(hoisted_names):
            trap_sym = insert_scatter_guard(sdfg, idx_name, emit_trap=False)
            if trap_sym is not None:
                dup_count_syms[idx_name] = trap_sym
            else:
                distinct.add(idx_name)

        # A rank>=2 idx array classified to a single contiguous varying dimension: guarded at
        # the loop's OWNING sdfg (may be nested -- the slice's fixed-dim expressions can
        # reference symbols, e.g. an outer loop variable, that only exist there), keyed by
        # (owner sdfg, name) since the same array name can be sliced differently per scope.
        # The guard STATES themselves are hoisted to the outermost enclosing loop that
        # natively defines those symbols (see :func:`_hoist_slice_region`): splicing them into
        # the loop's own immediate owning sdfg would turn that sdfg's trivial single-state
        # LoopToMap wrapper multi-state, blocking the later inline+collapse of the surrounding
        # map nest.
        sliced_dup_syms: dict = dict(row_guarded)
        for loop, idx_name, index_slice in sliced_guards:
            site = sites.get((id(loop), idx_name))
            if site is None or site.anchor is not None:
                continue
            host_region = slice_region(sdfg, loop, idx_name, index_slice)
            trap_sym = insert_scatter_guard(
                host_region.sdfg,
                idx_name,
                emit_trap=False,
                index_slice=index_slice,
                region=host_region,
            )
            if trap_sym is not None:
                sliced_dup_syms[(id(loop), idx_name)] = trap_sym

        counted: dict[tuple[int, str, str], str] = {}
        for loop, idx_name, site in rebuilt_guards:
            anchor = required(site.anchor)
            key = (id(anchor), site.name, str(site.window))
            if key not in counted:
                region = anchor.parent_graph
                split_definitions_from_readers(region, site.name, {anchor})
                guard = build_guard_states(
                    anchor.sdfg,
                    site.name,
                    emit_trap=False,
                    index_slice=site.window,
                    region=region,
                    derive_domain=anchor is loop,
                    # Around a map the loop's extents are not known, only whether a negative value can be a slot
                    lowest=0 if scatter_index_window(loop.sdfg, idx_name)[0] == 0 else EVERY_VALUE,
                    # The loop's extents are in its own SDFG's terms
                    reach=scatter_index_reach(loop.sdfg, idx_name) if anchor.sdfg is loop.sdfg else 0,
                )
                splice_guard_before(region, anchor, *guard)
                counted[key] = guard[3]
            sliced_dup_syms[(id(loop), idx_name)] = counted[key]

        for loop in scatter_loops:
            parent = loop.parent_graph
            if parent is None or loop not in parent.nodes():
                continue  # already removed by a sibling lift
            owner_sdfg = owning_sdfg(sdfg, loop)
            targets = frozenset(scatter_targets(sdfg, loop, joint_writes))

            if joint_dup_syms.get(id(loop)):
                # A joint key already answers for every dimension of this loop's writes, so its
                # counts alone decide the branch -- the per-array symbols below are empty here.
                cond = " + ".join(joint_dup_syms[id(loop)]) + " > 0"
                anchor = joint_anchors.get(id(loop), loop)
                meaning = guard_meaning(joint_dup_syms[id(loop)], "two iterations write the same element")
                premises = joint_guard_premises(sdfg, owner_sdfg, loop, guarded_joint_writes.get(id(loop), ()))
                _wrap_loop_in_dispatcher(
                    required(anchor).parent_graph, loop, cond, targets, anchor, meaning, premises=premises
                )
                continue

            # Find the dup-count symbol for any idx array this loop
            # scatters into. Loops with multiple idx arrays would need ALL
            # of them to be conflict-free for the parallel branch to be
            # safe; we OR the counts together so any positive count routes
            # to the sequential branch.
            loop_idx = _scatter_idx_arrays_for_loop(loop, owner_sdfg)
            loop_idx_syms = [
                dup_count_syms[i] for i in loop_idx if i in dup_count_syms and (id(loop), i) not in sliced_dup_syms
            ]
            loop_idx_syms += [sliced_dup_syms[(id(loop), i)] for i in loop_idx if (id(loop), i) in sliced_dup_syms]
            if loop_idx_syms:
                # Not before the loops above are lifted: a lift drops every mapping its nest does not read yet
                for sym in loop_idx_syms:
                    pass_symbol_down_to(owner_sdfg, sym)
                cond = " + ".join(loop_idx_syms) + " > 0"
                guarded = [i for i in loop_idx if i in dup_count_syms or (id(loop), i) in sliced_dup_syms]
                meaning = guard_meaning(loop_idx_syms, f"{' or '.join(guarded)} holds a value twice")
                premises = index_guard_premises(loop, owner_sdfg, dup_count_syms)
                _wrap_loop_in_dispatcher(parent, loop, cond, targets, meaning=meaning, premises=premises)
                continue
            unchecked = [i for i in loop_idx if i not in distinct]
            assert not unchecked, f"{loop.label} scatters through {unchecked}, which no guard checks"

            parallelize_loop(sdfg, loop, proven=True, contract_arrays=targets, propagate=False)
        # One propagation for the whole pass: every lift above skips its own (45 whole-SDFG runs on ls3df_scf).
        if scatter_loops:
            propagate_memlets_sdfg(sdfg)
        return (len(idx_arrays) + len(sliced_guards) + len(joint_writes)) or None


def needs_contract(
    root: SDFG,
    loop: LoopRegion,
    joint_writes: list,
    session: ProbeSession,
) -> bool:
    """Whether ``loop`` is parallel exactly under the scatter contract: refused as it stands (a loop already
    parallel needs no runtime check), and lifted once only its scatter targets' conflicts are waived (any other
    carried dependence, such as a compaction counter, keeps it sequential). A refusal for another reason than a
    scatter conflict ends the question, wherever the ``session`` got the verdict."""
    owner = owning_sdfg(root, loop)
    verdict = session.verdict(loop)
    if verdict.accepted or (verdict.refusal is not None and verdict.refusal.kind not in SCATTER_REFUSALS):
        return False
    targets = scatter_targets(root, loop, joint_writes)
    # The check proves one store's index one-to-one; the waiver below is of every conflict on its target
    bindings = _collect_indirect_bindings(loop, owner)

    def apart(first: subsets.Subset, second: subsets.Subset) -> bool:
        return lanes_apart(first, second, bindings, loop)

    # An update's unchecked form is already parallel (a reduction): its check pays only where it runs once, outside
    # every enclosing loop and map
    if updates_only(loop, targets) and get_parent_map_and_loop_scopes(root, loop, None):
        return False
    reads = own_slot_reads(loop, owner, targets, bindings)
    return not stores_may_meet(loop, targets, apart) and session.verdict(loop, frozenset(targets), reads).accepted


def updates_only(loop: LoopRegion, targets: Iterable[str]) -> bool:
    """Whether ``loop`` only read-modify-writes each of ``targets`` (``A[idx[i]] += v``): unchecked, it is a reduction."""
    from dace.transformation.passes.loop_to_reduce import only_read_modify_written  # avoid an import cycle

    return bool(targets) and all(only_read_modify_written(loop, name) for name in targets)


def scatter_targets(root: SDFG, loop: LoopRegion, joint_writes: list) -> set[str]:
    """The containers whose slots the check of ``loop`` keeps distinct: those of its joint writes, whose key says
    nothing of a store through another index beside them, else those its index arrays pick the slots of."""
    targets = {w.target for joint_loop, w in joint_writes if joint_loop is loop}
    if targets:
        return targets
    for scattered, _window in _scatter_idx_targets_for_loop(loop, owning_sdfg(root, loop)).values():
        targets |= scattered
    return targets


def own_slot_reads(loop: LoopRegion, owner: SDFG, targets: set[str], bindings: dict) -> frozenset[str]:
    """The ``targets`` that ``loop`` stores at one slot only and reads only there (``A[idx[i]] += v``), the slot
    spelled through the loaded indices (``bindings``): once the check shows the slots distinct, an iteration reads no
    element another one stores."""
    if any(m.data in targets for e in loop.all_interstate_edges() for m in e.data.get_read_memlets(owner.arrays)):
        return frozenset()
    slots: dict[str, set[tuple[str, ...] | None]] = {}
    for state in loop.states():
        for node in state.data_nodes():
            if node.data not in targets:
                continue
            for edge in state.in_edges(node) + state.out_edges(node):
                if edge.data.is_empty():
                    continue
                point = point_index_expressions(copied_side(edge_subset(state, edge, node), node, state))
                slot = None if point is None else tuple(substitute_indirect_bindings(x, bindings) for x in point)
                slots.setdefault(node.data, set()).add(slot)
    return frozenset(name for name, seen in slots.items() if len(seen) == 1 and None not in seen)


#: The refusals of a loop whose only conflicts may be its scatter's: colliding stores and the reads among them.
SCATTER_REFUSALS = frozenset({Refusal.NON_UNIQUE_WRITE, Refusal.OVERLAPPING_WRITES, Refusal.CARRIED_DEPENDENCE})


def detect_scatter_idx_arrays(sdfg: SDFG) -> set[str]:
    """Every ``idx`` array name used as an indirect-write index in any LoopRegion."""
    _, idx_arrays, sliced_guards, _joint = detect_scatter_loops_and_idx_arrays(sdfg)
    return idx_arrays | {idx_name for _loop, idx_name, _index_slice in sliced_guards}


def detect_scatter_loops_and_idx_arrays(sdfg: SDFG):
    """Scan ``sdfg`` (and nested SDFGs) for scatter loops; return
    ``(scatter_loops, idx_arrays, sliced_guards, joint_writes)``.

    A ``LoopRegion`` qualifies as a scatter loop iff any interstate edge in the
    region binds a symbol via ``sym := arr[loop_var]`` AND a write-memlet to a
    non-transient array inside the region's body references that symbol.

    A write whose target slot takes more than one index is reported separately, in
    ``joint_writes``, and its index arrays are deliberately kept OUT of ``idx_arrays``: guarding
    them one at a time asks each to be a permutation on its own, which is stronger than the loop
    needs and false for the shape this exists to handle (see
    :func:`joint_scatter_writes_for_loop`). A loop whose multi-dimensional indirect write cannot be
    keyed is dropped from the scan entirely rather than falling back to that stronger check.

    :param sdfg: The SDFG to scan; nested SDFGs are walked too.
    :returns: ``(list[LoopRegion], set[str], list[tuple], list[tuple])`` -- deterministic-order list
              of the scatter ``LoopRegion`` instances; the set of 1-D ``idx`` array names (guarded
              once, at ``sdfg``, over the whole array); the deterministic-order list of
              ``(loop, idx_name, ScatterIndexSlice)`` triples for a rank>=2 ``idx`` array whose
              subscript classified to a single contiguous varying dimension (see
              :func:`_classify_index_slice`) -- each guarded at its own loop's owning sdfg; and the
              ``(loop, JointScatterWrite)`` pairs to key across all of their dimensions.
    """
    scatter_loops: list = []
    idx_arrays: set[str] = set()
    sliced_guards: list = []
    joint_writes: list = []
    for sd in sdfg.all_sdfgs_recursive():
        for region in sd.all_control_flow_regions():
            if not (isinstance(region, LoopRegion) and region.loop_variable):
                continue
            joint = joint_scatter_writes_for_loop(region, sd)
            if joint is None:
                continue  # an indirect write this cannot key -- leave the loop sequential
            if joint:
                plans = [joint_guard_plan(sdfg, region, w) for w in joint]
                if all(p is not None for p in plans):
                    scatter_loops.append(region)
                    joint_writes += [(region, w) for w in joint]
                    continue
            # A keyable write whose guard cannot be placed (see :func:`joint_guard_plan`) falls
            # through to the per-index scan below, and is left sequential when that finds nothing
            # either. Those guards are strictly stronger -- each index array must be a permutation
            # on its own -- so this can trap a program whose index PAIRS are distinct, which is the
            # case the joint key exists for. It buys back the enclosing nest's rank.
            loop_arrays = _scatter_idx_targets_for_loop(region, sd)
            if not loop_arrays:
                continue
            scatter_loops.append(region)
            for idx_name, (_tgts, index_slice) in loop_arrays.items():
                if index_slice is None:
                    idx_arrays.add(idx_name)
                else:
                    sliced_guards.append((region, idx_name, index_slice))
    sliced_guards.sort(key=lambda t: (t[0].label, t[1]))
    return scatter_loops, idx_arrays, sliced_guards, joint_writes


def indirect_write_needs_injectivity(write: mm.Memlet) -> bool:
    """Whether an indirect write has to be proven collision-free before its loop may be lifted.

    A plain write does: two iterations landing on the same slot race, and which one survives is
    undefined. A WCR write does NOT. It is a read-modify-write the codegen lowers to an atomic
    combine, so colliding iterations fold into the slot one after another and the reducer's
    associativity makes the order immaterial -- ``bins[ip[i]] (+)= src[i]`` is correct for any
    ``ip`` whatever. Guarding one would demand a permutation the program never needed and abort
    on inputs it computes correctly.

    :param write: The write memlet.
    :returns: True for a plain write, False for an accumulation.
    """
    return write.wcr is None


def nested_write_is_accumulation(nsdfg_node: nodes.NestedSDFG, out_conn: str) -> bool:
    """Whether every write to ``out_conn`` INSIDE ``nsdfg_node`` carries a WCR.

    A ``dace.map`` scatter ``hist[bin[i]] += w[i]`` lowers to a NestedSDFG holding the WCR write
    against a write-only output connector while the connector's own outer edge stays plain, so
    the outer memlet alone does not say whether the write accumulates.

    :param nsdfg_node: The nested SDFG performing the write.
    :param out_conn: The output connector carrying it.
    :returns: True iff ``out_conn`` is written at least once and every such write is a WCR.
    """
    writes = [
        e.data
        for st in nsdfg_node.sdfg.states()
        for dn in st.data_nodes()
        if dn.data == out_conn
        for e in st.in_edges(dn)
        if e.data is not None and not e.data.is_empty()
    ]
    return bool(writes) and all(not indirect_write_needs_injectivity(m) for m in writes)


def used_outside(sdfg: SDFG, region: LoopRegion) -> set[str]:
    """The containers ``sdfg``'s states outside ``region`` access, and its interstate edges outside it read."""
    inside = set(region.all_control_flow_blocks())
    names = {n.data for st in sdfg.states() if st not in inside for n in st.data_nodes()}
    inner = set(region.all_interstate_edges())
    names |= {
        m.data for e in sdfg.all_interstate_edges() if e not in inner for m in e.data.get_read_memlets(sdfg.arrays)
    }
    return names


def rediscovered_per_iteration(window: ScatterIndexSlice, region: LoopRegion) -> bool:
    """Whether an enclosing loop computes the extent of ``window`` per iteration: a sparse row, too short to pay for a
    check each time it runs (amg_setup's ``agg[s_indices[j]]``)."""
    names = {str(sym) for sym in symbolic.pystr_to_symbolic(window.extent).free_symbols}
    outer = region.parent_graph
    while outer is not None and not isinstance(outer, SDFG):
        if isinstance(outer, LoopRegion) and names & region_assigned_symbols(outer):
            return True
        outer = outer.parent_graph
    return False


def scratch_scatter(sdfg: SDFG, idx_name: str, targets: set[str]) -> bool:
    """Whether a transient index array scatters into a transient: a program-filled map between local buffers, checked
    where it is used since a guard at the entry would read it before it is filled (nfa_frontier's frontier)."""
    return sdfg.arrays[idx_name].transient and any(sdfg.arrays[t].transient for t in targets)


def _scatter_idx_arrays_for_loop(region: LoopRegion, sdfg: SDFG) -> set[str]:
    """The scatter index-array names driving an indirect WRITE in ``region``."""
    return set(_scatter_idx_targets_for_loop(region, sdfg))


def _scatter_idx_targets_for_loop(
    region: LoopRegion, sdfg: SDFG, window_1d: bool = False
) -> dict[str, tuple[set[str], ScatterIndexSlice | None]]:
    """Map each index-array name driving an indirect WRITE in ``region`` to the arrays
    it writes through, plus (for a rank>=2 index array) the 1-D window the guard should scan.

    Recognises the lowered forms an ``out[idx[f(i)]] = ...`` scatter takes,
    where ``f(i)`` is any expression referencing the loop variable (a bare
    ``idx[i]`` or a strided ``idx[c*i + d]``):

    1. **Interstate-bound index** -- ``sym := idx[f(i)]`` on a loop interstate
       edge, with ``sym`` referenced in a write-memlet subset to a non-transient
       array (TSVC ``s4113``/``s491``/``vas`` and the symbolic-stride
       ``s4113_ssym``).
    2. **Inline-subscript index** -- the index array appears literally inside a
       write-memlet subset, ``out[idx[f(i)]]`` (the symbolic-stride ``vas_ssym``).
    3. **Nested-SDFG data-dependent write** -- a ``NestedSDFG`` writes a
       non-transient array with a data-dependent (fewer accesses than the subset
       spans) memlet whose write index traces back to an integer array read at
       ``[f(i)]`` (``ext_scatter_store``, lowered from a ``dace.map`` scatter).
    4. **Tasklet indexed write** -- ``__out[__ind] = v`` with ``__ind`` read from ``idx[f(i)]``, the index
       remap of a NumPy ``a[idx] = v`` (vexx_k's ``facb[nl] = ...``).

    A 1-D index array is always included (``index slice = None`` -- the guard scans the whole
    declared array; with ``window_1d``, the window the loop reads when it classifies). A rank>=2 index array (forms 1/2 only -- form 3 has no subscript AST to
    classify) is included only when :func:`_classify_index_slice` pins its subscript to a
    single contiguous varying dimension; otherwise it is dropped and the loop stays un-lifted
    for that array.

    :param region: The candidate loop region.
    :param sdfg: The SDFG owning ``region``'s arrays.
    :returns: ``{idx array name: (arrays scattered into, index slice or None)}`` (empty if
              ``region`` is not a scatter).
    """
    loop_var = region.loop_variable
    bindings = _collect_indirect_bindings(region, sdfg)
    chained = chained_bindings(region, sdfg, bindings)
    loop_arrays: dict[str, set[str]] = {}
    dim_nodes_by_arr: dict[str, list[ast.AST]] = {}
    outside: set[str] | None = None
    read: set[str] = set()
    slots: dict[str, list[subsets.Subset]] = {}
    # ``outer[inner[i]]``: distinct slots take distinct values of both
    chains: list[tuple[str, str]] = []
    for state in region.states():
        for node in state.data_nodes():
            if not is_written(state, node):
                continue
            desc = sdfg.arrays.get(node.data)
            if desc is None:
                continue
            if desc.transient:
                # A transient the loop alone uses is iteration scratch, one it reads is state it consults
                # (nfa_frontier's ``enabled[s]``); only one the loop writes for later is a scatter target
                if outside is None:
                    outside = used_outside(sdfg, region)
                    read = {n.data for st in region.states() for n in st.data_nodes() if is_read(st, n)} | {
                        m.data for e in region.all_interstate_edges() for m in e.data.get_read_memlets(sdfg.arrays)
                    }
                if node.data not in outside:
                    continue
            for e in state.in_edges(node):
                if e.data.is_empty() or not indirect_write_needs_injectivity(e.data):
                    continue
                written = copied_side(edge_subset(state, e, node), node, state)
                # A transient the loop reads only inside the slot it writes (QE vexx's column ``big_result_d[:, ibnd -
                # 1]``, updated in place) is still a scatter target: distinct slots keep each iteration to its own.
                if (
                    desc.transient
                    and node.data in read
                    and not reads_within_slot(region, sdfg, node.data, written, bindings.keys() | chained.keys())
                ):
                    continue
                # A span between two loaded bounds overlaps others although the bounds are distinct: no guard here
                # asks for that.
                if any(
                    begin != end and str(sym) in bindings.keys() | chained.keys()
                    for begin, end, _ in written.ndrange()
                    for sym in symbolic.pystr_to_symbolic(begin).free_symbols
                    | symbolic.pystr_to_symbolic(end).free_symbols
                ):
                    return {}
                found: dict[str, list[ast.AST] | None] = {}
                # Form 1: interstate-bound index symbol referenced in the write subset.
                for sym in written.free_symbols:
                    chain = [str(sym)]
                    if str(sym) not in bindings and str(sym) in chained:
                        outer, inner = chained[str(sym)]
                        found.setdefault(outer, None)
                        chains.append((outer, bindings[inner][0]))
                        chain = [inner]
                    for name in chain:
                        binding = bindings.get(name)
                        if binding is not None:
                            found.setdefault(binding[0], binding[1])
                # Form 2: index array inline-subscripted inside the write subset.
                for arr, dim_nodes in _inline_indirect_idx_arrays(written, loop_var, sdfg).items():
                    found.setdefault(arr, dim_nodes)
                # Form 4: a tasklet writing through its index input.
                for arr, dim_nodes in _tasklet_indexed_write(state, e, loop_var, sdfg).items():
                    found.setdefault(arr, dim_nodes)
                if not slot_follows_index(written, bindings.keys() | chained.keys(), region):
                    return {}
                # Each store is checked alone, so a second slot of one target can meet the first in another iteration
                # A second slot apart from the first by a constant (QE vexx's ``temppsic_nc_d[nl - 1, 0, ..]`` and
                # ``[nl - 1, 1, ..]``) never meets it, whatever the index.
                if found:
                    seen = slots.setdefault(node.data, [])
                    if any(
                        str(other) != str(written)
                        and not apart_by_constant(other, written)
                        and not lanes_apart(other, written, bindings, region)
                        for other in seen
                    ):
                        return {}
                    seen.append(written)
                for arr, dim_nodes in found.items():
                    loop_arrays.setdefault(arr, set()).add(node.data)
                    if dim_nodes is not None:
                        dim_nodes_by_arr.setdefault(arr, dim_nodes)
        # Form 3: nested-SDFG data-dependent write.
        for arr, targets in _nested_dynamic_scatter_idx_arrays(state, sdfg, region).items():
            for target, slot in targets.items():
                if slot is None:
                    return {}
                seen = slots.setdefault(target, [])
                if any(str(other) != str(slot) and not apart_by_constant(other, slot) for other in seen):
                    return {}
                seen.append(slot)
                loop_arrays.setdefault(arr, set()).add(target)

    result: dict[str, tuple[set[str], ScatterIndexSlice | None]] = {}
    for arr, tgts in loop_arrays.items():
        desc = sdfg.arrays[arr]
        one_dim = len(desc.shape) == 1
        dim_nodes = dim_nodes_by_arr.get(arr)
        if one_dim and dim_nodes is not None and not index_read_injective(dim_nodes[0], region):
            return {}
        if one_dim and scratch_scatter(sdfg, arr, tgts):
            # The window the loop reads, right before it: the rest of a local index array may hold nothing yet
            window = None if dim_nodes is None else _classify_index_slice(desc, dim_nodes, region)
            if window is not None and not rediscovered_per_iteration(window, region):
                result[arr] = (tgts, window if window_1d else None)
            continue
        if one_dim and (not window_1d or dim_nodes is None):
            result[arr] = (tgts, None)
            continue
        if dim_nodes is None:
            continue  # form 3 only -- no subscript AST to classify, stays excluded.
        index_slice = _classify_index_slice(desc, dim_nodes, region)
        if index_slice is not None or one_dim:
            result[arr] = (tgts, index_slice)
    for chain in chains:
        if not all(arr in result for arr in chain):
            for arr in chain:
                result.pop(arr, None)
    return result


def apart_by_constant(first: subsets.Subset, second: subsets.Subset) -> bool:
    """Whether two point slots differ in some dimension that each fixes to a different integer."""
    if len(first) != len(second):
        return False
    for (b1, e1, step1), (b2, e2, step2) in zip(first.ndrange(), second.ndrange()):
        b1, e1, b2, e2 = (symbolic.pystr_to_symbolic(x) for x in (b1, e1, b2, e2))
        if b1 == e1 and b2 == e2 and b1.is_Integer and b2.is_Integer and b1 != b2:
            return True
    return False


def lanes_apart(
    first: subsets.Subset, second: subsets.Subset, bindings: dict[str, tuple[str, list[ast.AST]]], region: LoopRegion
) -> bool:
    """Whether two point slots are lanes of one unrolled loop: each is a symbol bound to the same 1-D index array read
    at ``a*i + k``, the two offsets differ, and by less than one trip's advance ``a * stride``. No two (iteration,
    lane) pairs then read one index position, so the guard that the index array holds no duplicate keeps the slots
    apart (TSVC s353 unrolled by 17: ``b[ip[i + k]]``, ``0 <= k < 17``, step 17)."""
    stride = symbolic.pystr_to_symbolic(str(loop_analysis.get_loop_stride(region)))
    if not stride.is_Integer or stride == 0:
        return False
    loop_var = symbolic.pystr_to_symbolic(region.loop_variable)
    indices = []
    # Each slot must be one point bound to an index expression of the loop variable
    for slot in (first, second):
        if len(slot) != 1:
            return False
        begin, end = slot.ndrange()[0][:2]
        if str(begin) != str(end) or str(begin) not in bindings:
            return False
        array, dim_nodes = bindings[str(begin)]
        if len(dim_nodes) != 1:
            return False
        indices.append((array, symbolic.pystr_to_symbolic(ast.unparse(dim_nodes[0]))))
    (array1, index1), (array2, index2) = indices
    if array1 != array2:
        return False
    scale = index1.diff(loop_var)
    offset = symbolic.simplify(index1 - index2)
    if not scale.is_Integer or scale != index2.diff(loop_var) or not offset.is_Integer:
        return False
    return 0 < abs(int(offset)) < abs(int(scale) * int(stride))


def reads_within_slot(region: LoopRegion, sdfg: SDFG, name: str, slot: subsets.Subset, names: set[str]) -> bool:
    """Whether every read of ``name`` in ``region`` stays inside ``slot``: in each dimension ``slot`` picks by a loaded
    index of ``names``, the read names that same point. An interstate-edge read, or a slot no loaded index picks,
    says nothing of which iteration's element it reads."""
    if any(m.data == name for e in region.all_interstate_edges() for m in e.data.get_read_memlets(sdfg.arrays)):
        return False
    picked = [
        dim
        for dim, (begin, end, step) in enumerate(slot.ndrange())
        if begin == end and not names.isdisjoint(str(sym) for sym in symbolic.pystr_to_symbolic(begin).free_symbols)
    ]
    if not picked:
        return False
    for state in region.states():
        for node in state.data_nodes():
            if node.data != name:
                continue
            for edge in state.out_edges(node):
                if edge.data.is_empty():
                    continue
                subset = copied_side(edge_subset(state, edge, node), node, state)
                if len(subset) != len(slot):
                    return False
                ranges = subset.ndrange()
                if any(ranges[dim][0] != ranges[dim][1] or ranges[dim][0] != slot.ndrange()[dim][0] for dim in picked):
                    return False
    return True


def loop_varying_symbols(region: LoopRegion) -> set[str]:
    """The symbols that change while ``region`` runs: its variable, those its edges assign, and the iterators of the
    loops and maps inside it."""
    return region_assigned_symbols(region) | {region.loop_variable} | inner_iterator_spans(region).keys()


def inner_iterator_spans(region: LoopRegion) -> dict[str, int | None]:
    """The iterator of each loop and map inside ``region``, with the distance from its first value to its last where
    both are numbers."""
    bounds = [
        (inner.loop_variable, loop_analysis.get_init_assignment(inner), loop_analysis.get_loop_end(inner))
        for inner in region.all_control_flow_regions()
        if isinstance(inner, LoopRegion) and inner is not region and inner.loop_variable
    ]
    for block in region.all_control_flow_blocks():
        for node, _ in block.all_nodes_recursive() if isinstance(block, SDFGState) else []:
            if isinstance(node, nodes.MapEntry):
                bounds += [(param, lb, ub) for param, (lb, ub, _) in zip(node.map.params, node.map.range.ranges)]
    spans: dict[str, int | None] = {}
    for name, first, last in bounds:
        distance = None if first is None or last is None else symbolic.simplify(last - first)
        known = distance is not None and distance.is_Integer and spans.get(name, 0) is not None
        spans[name] = max(spans.get(name, 0), abs(int(distance))) if known else None
    return spans


def slot_follows_index(subset: subsets.Subset, names: set[str], region: LoopRegion) -> bool:
    """Whether distinct values of the loaded indices ``names`` give distinct slots of ``subset``. A dimension that reads
    one is ``a*idx + r`` in it alone: two loaded indices can each be distinct and their sum not (``a[i] + b[i]``). ``r``
    holds still over ``region``, but for iterators inside it that move it by less than ``a`` (``3*idx[i] + d`` with
    ``d < 3``). Says nothing of ``out[k % 4]``, nor of ``out[i + k]``."""
    varying = loop_varying_symbols(region) - names
    spans = inner_iterator_spans(region)
    for begin, _, _ in subset.ndrange():
        free = {str(sym) for sym in symbolic.pystr_to_symbolic(begin).free_symbols}
        loaded = free & names
        if not loaded:
            continue
        if len(loaded) != 1:
            return False
        coefficients = symbolic.affine_coefficients(str(begin), next(iter(loaded)))
        if coefficients is None or not coefficients[0].is_Integer or coefficients[0] == 0:
            return False
        scale, offset = coefficients
        moved = 0
        for name in free & varying:
            part = symbolic.affine_coefficients(str(offset), name)
            if spans.get(name) is None or part is None or not part[0].is_Integer:
                return False
            moved += abs(int(part[0])) * spans[name]
        if moved >= abs(int(scale)):
            return False
    return True


def scatter_slot_uses(sdfg: SDFG, idx_name: str) -> list[tuple[str | None, str, symbolic.SymbolicType]]:
    """``(slot, value, extent)`` for every place ``sdfg``'s own scatter loops subscript with a value of ``idx_name``:
    the subscript ``slot``, an expression of ``value``, into ``extent`` elements. ``slot`` is ``None`` for a write
    whose subscript is not seen (a nested SDFG's), with the target's extent."""
    uses: list[tuple[str | None, str, symbolic.SymbolicType]] = []
    for region in sdfg.all_control_flow_regions():
        if not (isinstance(region, LoopRegion) and region.loop_variable):
            continue
        entry = _scatter_idx_targets_for_loop(region, sdfg).get(idx_name)
        if entry is not None:
            seen = loop_slot_uses(region, sdfg, idx_name)
            uses += seen or [(None, idx_name, extent) for extent in target_extents(sdfg, entry[0])]
    return uses


def target_extents(sdfg: SDFG, targets: set[str]) -> list[symbolic.SymbolicType | None]:
    """The extent of each one-dimensional array of ``targets``, ``None`` for any other."""
    extents = []
    for name in sorted(targets):
        desc = sdfg.arrays.get(name)
        extents.append(desc.shape[0] if isinstance(desc, data.Array) and len(desc.shape) == 1 else None)
    return extents


def loop_slot_uses(region: LoopRegion, sdfg: SDFG, idx_name: str) -> list[tuple[str, str, symbolic.SymbolicType]]:
    """The subscripts of ``region``'s stores that read ``idx_name`` (:func:`scatter_slot_uses`)."""
    bindings = _collect_indirect_bindings(region, sdfg)
    chained = chained_bindings(region, sdfg, bindings)
    loaded = {symbol for symbol, (array, _) in bindings.items() if array == idx_name}
    loaded |= {symbol for symbol, (outer, _) in chained.items() if outer == idx_name}
    through = {symbol: inner for symbol, (_, inner) in chained.items() if bindings[inner][0] == idx_name}
    element = SLOT_VALUE
    uses: list[tuple[str, str, symbolic.SymbolicType]] = []
    chains_used: set[str] = set()
    for state in region.states():
        for node in state.data_nodes():
            desc = sdfg.arrays.get(node.data)
            if desc is None or not is_written(state, node):
                continue
            for edge in state.in_edges(node):
                if edge.data.is_empty():
                    continue
                written = copied_side(edge_subset(state, edge, node), node, state)
                for (begin, _, _), extent in zip(written.ndrange(), desc.shape):
                    free = {str(sym) for sym in symbolic.pystr_to_symbolic(begin).free_symbols}
                    uses += [(str(begin), symbol, extent) for symbol in sorted(free & loaded)]
                    chains_used |= free & through.keys()
                    inline = inline_index_slot(str(begin), idx_name, element)
                    if inline is not None:
                        uses.append((inline, element, extent))
                uses += tasklet_slot_uses(state, edge, idx_name, desc)
        for target, slot in _nested_dynamic_scatter_idx_arrays(state, sdfg, region).get(idx_name, {}).items():
            if slot is None:
                continue
            for (begin, _, _), extent in zip(slot.ndrange(), sdfg.arrays[target].shape):
                if element in {str(sym) for sym in symbolic.pystr_to_symbolic(begin).free_symbols}:
                    uses.append((str(begin), element, extent))
    for e in region.all_interstate_edges():
        for lhs, rhs in (e.data.assignments or {}).items():
            if lhs not in chains_used:
                continue
            tree = ast.parse(str(rhs), mode="eval").body
            while isinstance(tree, ast.Call):
                tree = tree.args[0]
            outer = sdfg.arrays[chained[lhs][0]]
            uses.append((astutils.unparse(tree.slice), through[lhs], outer.shape[0]))
    return uses


def inline_index_slot(expr: str, idx_name: str, element: str) -> str | None:
    """``expr`` with its reads of ``idx_name`` named ``element``, or ``None`` when it has none."""
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None
    found = False

    class Name(ast.NodeTransformer):
        def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
            nonlocal found
            if isinstance(node.value, ast.Name) and node.value.id == idx_name:
                found = True
                return ast.Name(element)
            return self.generic_visit(node)

    renamed = Name().visit(tree)
    return astutils.unparse(renamed.body) if found else None


def tasklet_slot_uses(
    state: SDFGState, edge: MultiConnectorEdge[mm.Memlet], idx_name: str, target: data.Data
) -> list[tuple[str, str, symbolic.SymbolicType]]:
    """The subscripts of ``out[...] = v`` in the tasklet ``edge`` leaves, where a connector reads ``idx_name``."""
    tasklet = edge.src
    if not isinstance(tasklet, nodes.Tasklet) or tasklet.language is not dtypes.Language.Python:
        return []
    connectors = {
        read.dst_conn
        for read in state.in_edges(tasklet)
        if not read.data.is_empty() and read.data.data == idx_name and read.dst_conn
    }
    uses = []
    for statement in tasklet.code.code if isinstance(tasklet.code.code, list) else []:
        for store in statement.targets if isinstance(statement, ast.Assign) else []:
            if not (isinstance(store, ast.Subscript) and getattr(store.value, "id", None) == edge.src_conn):
                continue
            for dim, extent in zip(_subscript_dims(store.slice), target.shape):
                names = {n.id for n in ast.walk(dim) if isinstance(n, ast.Name)}
                uses += [(astutils.unparse(dim), conn, extent) for conn in sorted(names & connectors)]
    return uses


def index_read_injective(subscript: ast.AST, region: LoopRegion) -> bool:
    """Whether ``idx[subscript]`` reads a new element every iteration, so that distinct elements of ``idx`` give
    distinct slots. A symbolic scale counts when the loop's end divides by it, or it is known nonzero."""
    coefficients = symbolic.affine_coefficients(astutils.unparse(subscript), region.loop_variable)
    if coefficients is None:
        return False
    scale = coefficients[0]
    if scale.is_nonzero:
        return True
    end = loop_analysis.get_loop_end(region)
    return end is not None and any(
        str(call.args[1]) == str(scale) for call in end.atoms(symbolic.py_floor, symbolic.int_floor)
    )


def _classify_index_slice(desc: data.Array, dim_nodes: list[ast.AST], region: LoopRegion) -> ScatterIndexSlice | None:
    """Classify a rank>=2 index-array subscript ``arr[dim_nodes...]`` against ``region``'s loop
    variable: accepted iff exactly one dimension is affine in the loop variable and every other
    dimension is loop-invariant. ``ScatterConflictCheck`` scans its input through a flat
    pointer, so the varying dimension's per-iteration element stride (its affine coefficient,
    times the loop's own stride, times ``desc.strides[dim]``) must additionally resolve to 1 --
    a genuinely contiguous window. Returns ``None`` (leave the loop un-lifted) on any mismatch.
    """
    if len(dim_nodes) != len(desc.shape):
        return None
    loop_var = region.loop_variable
    varying = [
        d for d, node in enumerate(dim_nodes) if loop_var in {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
    ]
    if len(varying) != 1:
        return None
    dim = varying[0]

    init = loop_analysis.get_init_assignment(region)
    end = loop_analysis.get_loop_end(region)
    lstride = loop_analysis.get_loop_stride(region)
    if init is None or end is None or lstride is None:
        return None

    coefficients = symbolic.affine_coefficients(astutils.unparse(dim_nodes[dim]), loop_var)
    if coefficients is None:
        return None
    coeff, const = coefficients

    elem_stride = symbolic.simplify(coeff * lstride * desc.strides[dim])
    if symbolic.simplify(elem_stride - 1) != 0:
        return None  # not contiguous -- unsafe for the flat-pointer conflict-check scan

    extent = symbolic.simplify(symbolic.py_floor(end - init, lstride) + 1)
    offset = symbolic.simplify(coeff * init + const)
    fixed: dict[int, str] = {d: astutils.unparse(node) for d, node in enumerate(dim_nodes) if d != dim}
    return ScatterIndexSlice(dim=dim, offset=str(offset), extent=str(extent), stride="1", fixed=fixed)


class JointScatterWrite(NamedTuple):
    """One indirect write whose target SLOT is chosen by more than one subscript dimension.

    ``dim_exprs`` holds the target's index per dimension, written in terms of the loop variable and
    of index-array reads (``Xi_0[j]``); ``mask_expr`` is the read deciding whether the write happens
    at all, ``None`` for an unconditional one.
    """

    target: str
    dim_exprs: tuple[str, ...]
    mask_expr: str | None


def joint_key_read_arrays(write: JointScatterWrite) -> set[str]:
    """Every array name subscripted inside ``write``'s index and mask expressions."""
    names: set[str] = set()
    for expr in write.dim_exprs + ((write.mask_expr,) if write.mask_expr else ()):
        for node in ast.walk(ast.parse(expr, mode="eval")):
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
                names.add(node.value.id)
    return names


class JointGuardPlan(NamedTuple):
    """Where a joint guard's states go, and which enclosing parallel scopes its key must cover.

    ``map_dims`` is one ``(param, extent)`` per map scope crossed on the way out. Crossing one
    means the guard now answers for every value of that param at once, so the key grows a
    dimension for it -- flattened into the single dimension the conflict check reads. The order is
    outermost-first within one climb step and inner-step-first across steps; either way each param
    is paired with its own radix, so the flat position stays a bijection, which is all a key used
    only for equality needs.
    """

    host_sdfg: SDFG
    host_region: ControlFlowRegion
    anchor: ControlFlowBlock
    map_dims: tuple[tuple[str, symbolic.SymbolicType], ...]


def owner_is_trivial_map_wrapper(owner_sdfg: SDFG) -> bool:
    """Whether ``owner_sdfg`` is a ONE-BLOCK nested sdfg sitting inside a map scope.

    That is the shape ``LoopToMap`` leaves behind, and states may not be added to it: a
    multi-state nested sdfg in a map scope cannot be inlined, so the surrounding map nest never
    collapses and every map in it stays one-dimensional (``MarkTileDims`` then refuses the whole
    nest for want of ``K`` params). The guard has to be placed further out -- see
    :func:`joint_guard_plan`.
    """
    nsdfg = owner_sdfg.parent_nsdfg_node
    if nsdfg is None or owner_sdfg.parent is None:
        return False
    if owner_sdfg.parent.entry_node(nsdfg) is None:
        return False
    return len(owner_sdfg.nodes()) == 1


def map_scope_chain(state: SDFGState, node: nodes.Node) -> list[nodes.MapEntry] | None:
    """The map entries enclosing ``node`` in ``state``, outermost first.

    :returns: the chain, or ``None`` when a scope on it is not a map -- a Consume scope has no
        ``map`` to read an extent off, and its iteration count is a runtime stream property rather
        than a range, so a key cannot be sized to cover it.
    """
    chain: list[nodes.MapEntry] = []
    entry = state.entry_node(node)
    while entry is not None:
        if not isinstance(entry, nodes.MapEntry):
            return None
        chain.append(entry)
        entry = state.entry_node(entry)
    chain.reverse()
    return chain


def joint_guard_plan(root: SDFG, loop: LoopRegion, write: JointScatterWrite) -> JointGuardPlan | None:
    """Where to put the guard for ``loop``, climbing out of any trivial map wrapper on the way.

    Placing the states beside the loop is the normal answer and needs no climb. When the loop's
    owning sdfg is one of the wrappers :func:`owner_is_trivial_map_wrapper` describes, the states
    move to the region holding that wrapper's own state, and the key grows one dimension per map
    scope crossed -- the guard is now answering for the whole parallel scope at once, which is the
    right question anyway: the crossed maps are already parallel, so an injective key over the
    joint space is exactly what makes the write race-free.

    Climbing is refused, and the caller left to fall back to the per-index guards, when the move
    would change what the key MEANS rather than merely where it is computed:

    * a crossed map that is not ``0:N:1`` -- the flattened key position would need the general
      affine inverse, and no shape here has ever needed it;
    * a nested sdfg that RENAMES a symbol the key reads (its ``symbol_mapping`` is not the
      identity there), since the index expressions are written in the inner names;
    * a target or index array that the host sdfg does not have under the same name, or that is a
      View there -- the read would bind to nothing.

    :returns: the plan, or ``None`` when the guard cannot be placed without changing its meaning.
    """
    owner = owning_sdfg(root, loop)
    plan = JointGuardPlan(owner, loop.parent_graph, loop, ())
    if not owner_is_trivial_map_wrapper(owner):
        return plan

    free: set[str] = set()
    for expr in write.dim_exprs + ((write.mask_expr,) if write.mask_expr else ()):
        free |= {str(sym) for sym in symbolic.pystr_to_symbolic(expr).free_symbols}
    free.discard(loop.loop_variable)

    current = owner
    dims: list[tuple[str, symbolic.SymbolicType]] = []
    while owner_is_trivial_map_wrapper(current):
        nsdfg = current.parent_nsdfg_node
        state = current.parent
        if any(str(nsdfg.symbol_mapping.get(sym, sym)) != sym for sym in sorted(free)):
            return None
        chain = map_scope_chain(state, nsdfg)
        if chain is None:
            return None
        for entry in chain:
            for param, (lb, ub, step) in zip(entry.map.params, entry.map.range.ranges):
                if symbolic.simplify(lb) != 0 or symbolic.simplify(step) != 1:
                    return None
                dims.append((param, symbolic.simplify(ub + 1)))
        current = state.sdfg
        plan = JointGuardPlan(current, state.parent_graph, state, tuple(dims))

    # Parsed last: every refusal above is cheaper than walking the index expressions' ASTs.
    for name in sorted({write.target} | joint_key_read_arrays(write)):
        desc = plan.host_sdfg.arrays.get(name)
        if desc is None or isinstance(desc, data.View):
            return None
    return plan


def point_index_expressions(subset) -> list[str] | None:
    """Per-dimension index of a subset addressing exactly one element, or ``None`` if it spans."""
    exprs: list[str] = []
    for rb, re_, _ in subset.ndrange():
        if (
            symbolic.simplify(
                as_expr(symbolic.pystr_to_symbolic(str(rb))) - as_expr(symbolic.pystr_to_symbolic(str(re_)))
            )
            != 0
        ):
            return None
        exprs.append(str(rb))
    return exprs


def substitute_indirect_bindings(expr: str, bindings: dict[str, tuple[str, list[ast.AST]]]) -> str:
    """Rewrite every bound scatter symbol in ``expr`` back into the index-array read it stands for.

    The frontend hoists a scatter index onto an interstate edge (``__sym := Xi_0[j]``) and leaves
    only the symbol in the write subset, so a subset read straight off the edge names symbols rather
    than the data they came from.
    """

    class Expand(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name):
            binding = bindings.get(node.id)
            if binding is None:
                return node
            arr, dim_nodes = binding
            return ast.parse(f"{arr}[{', '.join(astutils.unparse(d) for d in dim_nodes)}]", mode="eval").body

    return astutils.unparse(Expand().visit(ast.parse(expr, mode="eval").body))


def region_assigned_symbols(region: LoopRegion) -> set[str]:
    """Symbols an interstate edge inside ``region`` assigns, i.e. those that vary per iteration."""
    return {lhs for e in region.all_interstate_edges() for lhs in (e.data.assignments or {})}


def key_map_can_read(expr: str, sdfg: SDFG, loop_var: str, varying: set[str]) -> bool:
    """Whether ``expr`` is computable outside the loop body, one value per iteration.

    Array subscripts and the loop variable are readable from the key map; anything else must hold
    still for the loop's whole execution, since the key map has no access to a value that a body
    interstate edge recomputes on the way to the write.
    """
    tree = ast.parse(expr, mode="eval").body
    subscripted = {
        node.value.id for node in ast.walk(tree) if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
    }
    for node in ast.walk(tree):
        if not isinstance(node, ast.Name) or node.id in subscripted or node.id == loop_var:
            continue
        # A bare container is not wired into the key map: only subscripts become its connectors.
        if node.id in varying or node.id in sdfg.arrays:
            return False
    return True


def enclosing_branch_condition(
    block, region: LoopRegion, bindings: dict[str, tuple[str, list[ast.AST]]]
) -> tuple[str | None, bool]:
    """The condition gating ``block`` inside ``region``, rewritten into index-array reads.

    A masked-off iteration writes nothing, so it must not be keyed onto a slot another iteration
    writes -- which means the mask has to be READABLE from the key map, not merely known to exist.
    Returns ``(expr, True)`` when every enclosing conditional resolves, ``(None, False)`` when one
    does not: an ``else`` branch, whose condition is the negation of a list this does not
    reconstruct.
    """
    conds: list[str] = []
    cur = block
    while cur is not None and cur is not region:
        parent = cur.parent_graph
        if isinstance(parent, ConditionalBlock):
            branch = next((cond for cond, body in parent.branches if body is cur), None)
            if branch is None:
                return None, False
            conds.append(substitute_indirect_bindings(branch.as_string, bindings))
        cur = parent
    if not conds:
        return None, True
    return " and ".join(f"({c})" for c in conds), True


def joint_scatter_writes_for_loop(region: LoopRegion, sdfg: SDFG) -> list[JointScatterWrite] | None:
    """Indirect writes in ``region`` whose target slot is picked by more than one dimension.

    ``N_[Xiv[j], Yiv[j]] = ...`` is the shape. Guarding ``Xiv`` and ``Yiv`` separately -- what the
    one-array-per-guard path does -- demands each be a permutation on its own, far more than the
    loop needs: mandelbrot2's ``Xiv`` holds ``XN`` distinct values across ``XN*YN`` entries while
    the PAIR is injective. Only the flattened slot an iteration writes says whether two iterations
    collide, so a write with any indirect dimension is keyed across all of its dimensions.

    :returns: The writes to key jointly (possibly empty), or ``None`` when the loop has an indirect
              multi-dimensional write that cannot be keyed -- an unresolved mask, a subset that
              spans, or an index built from a symbol the body recomputes. The caller must then leave
              the loop alone: falling back to per-array guards would trap a correct program.
    """
    loop_var = region.loop_variable
    bindings = _collect_indirect_bindings(region, sdfg)
    varying = region_assigned_symbols(region) - set(bindings)
    writes: list[JointScatterWrite] = []
    for state in region.states():
        for node in state.data_nodes():
            desc = sdfg.arrays.get(node.data)
            if not isinstance(desc, data.Array) or len(desc.shape) < 2:
                continue
            for e in state.in_edges(node):
                if e.data is None or e.data.is_empty() or not indirect_write_needs_injectivity(e.data):
                    continue
                subset = copied_side(edge_subset(state, e, node), node, state)
                if len(subset) != len(desc.shape):
                    continue
                if not (
                    any(str(s) in bindings for s in subset.free_symbols)
                    or _inline_indirect_idx_arrays(subset, loop_var, sdfg)
                ):
                    continue  # a plain affine write -- the existing rules decide it
                if one_index_over_fixed_slabs(subset, bindings, loop_var, varying, sdfg):
                    continue  # one index picks the slab: the per-index guard is the exact question
                raw = point_index_expressions(subset)
                if raw is None:
                    return None
                exprs = [substitute_indirect_bindings(x, bindings) for x in raw]
                if not all(key_map_can_read(x, sdfg, loop_var, varying) for x in exprs):
                    return None
                mask, ok = enclosing_branch_condition(state, region, bindings)
                if not ok or (mask is not None and not key_map_can_read(mask, sdfg, loop_var, varying)):
                    return None
                write = JointScatterWrite(target=node.data, dim_exprs=tuple(exprs), mask_expr=mask)
                if any(may_meet_elsewhere(write, other) for other in writes):
                    return None
                writes.append(write)
    return writes


def may_meet_elsewhere(a: JointScatterWrite, b: JointScatterWrite) -> bool:
    """Whether two separately keyed writes can hit one slot in different iterations: same target, different slot
    expressions, and no dimension holding two different constants (``out[x[i], 0]`` and ``out[x[i], 1]``)."""
    return (
        a.target == b.target
        and a.dim_exprs != b.dim_exprs
        and not any(x != y and x.isdecimal() and y.isdecimal() for x, y in zip(a.dim_exprs, b.dim_exprs))
    )


def one_index_over_fixed_slabs(subset, bindings: dict, loop_var: str, varying: set[str], sdfg: SDFG) -> bool:
    """Whether exactly one dimension of the indirect write ``subset`` depends on the iteration, as a point: every other
    dimension is the same range in all iterations (``psic[0:nvec, gmap[i]]``), so two iterations collide exactly when
    their indices do."""
    moving, spanning = 0, 0
    for begin, end, _step in subset.ndrange():
        names = symbolic.free_symbol_names([begin, end]).keys()
        if not names & (set(bindings) | varying | {loop_var}) and not (
            _inline_indirect_idx_arrays(begin, loop_var, sdfg) or _inline_indirect_idx_arrays(end, loop_var, sdfg)
        ):
            spanning += begin != end
            continue
        moving += 1
        if begin != end:
            return False
    return moving == 1 and spanning > 0


def replicate_read(sdfg: SDFG, region: LoopRegion, state: SDFGState, name: str) -> nodes.AccessNode:
    """Add a read of ``name`` to ``state``, re-establishing the binding when it is a view.

    A view carries no data of its own, so reading ``Xi_0[j]`` in a new state means re-adding the
    edge that binds ``Xi_0`` to ``Xi``; it is copied off the body state that already reads it. The
    memlet is deep-copied rather than shared -- validation rejects one Memlet object on two edges.
    """
    node = state.add_read(name)
    if not isinstance(sdfg.arrays[name], data.View):
        return node
    for body_state in region.states():
        for candidate in body_state.data_nodes():
            if candidate.data != name:
                continue
            edge = sdutil.get_view_edge(body_state, candidate)
            if edge is None or edge.dst is not candidate:
                continue
            src = replicate_read(sdfg, region, state, edge.src.data)
            state.add_edge(src, edge.src_conn, node, edge.dst_conn, copy.deepcopy(edge.data))
            return node
    return node


def flat_index_bound(desc: data.Array) -> symbolic.SymbolicType:
    """One past the largest flat offset ``desc`` can address, i.e. the domain its slots live in."""
    return symbolic.simplify(1 + sum((s - 1) * st for s, st in zip(desc.shape, desc.strides)))


def expr_identifiers(expr: str) -> set[str]:
    """Every ``ast.Name`` identifier appearing anywhere in ``expr``."""
    return {node.id for node in ast.walk(ast.parse(expr, mode="eval").body) if isinstance(node, ast.Name)}


def expr_has_subscript(expr: str) -> bool:
    """Whether ``expr`` contains any array subscript."""
    return any(isinstance(node, ast.Subscript) for node in ast.walk(ast.parse(expr, mode="eval").body))


def project_independent_map_dims(
    plan: JointGuardPlan, loop: LoopRegion, write: JointScatterWrite
) -> tuple[
    tuple[tuple[str, symbolic.SymbolicType], ...], tuple[int, ...], tuple[tuple[str, symbolic.SymbolicType], ...]
]:
    """Drop crossed map dims that act as injective affine target indices.

    If a crossed map parameter ``p`` is absent from ``write.mask_expr`` and some target dimension
    ``d`` is injective affine in ``p`` alone (free of subscripts, ``loop.loop_variable``, and all
    other crossed map parameters), then distinct values of ``p`` always address distinct slices of
    ``write.target``, and dimension ``d`` leaves the key. When ``p`` appears in no other dimension
    the key is the same for every ``p`` and ``p`` leaves it too. When it does (``A[k, idx[k, i]]``),
    ``p`` becomes a row axis of the key: one row per value of ``p``, checked for duplicates alone.

    :returns: ``(active map dims, kept target dims, row map dims)``.
    """
    all_target_dims = tuple(range(len(write.dim_exprs)))
    if not plan.map_dims:
        return (), all_target_dims, ()

    mask_ids = expr_identifiers(write.mask_expr) if write.mask_expr is not None else set()
    dim_ids = [expr_identifiers(expr) for expr in write.dim_exprs]
    dim_subscripts = [expr_has_subscript(expr) for expr in write.dim_exprs]
    all_varying = {loop.loop_variable} | {param for param, extent in plan.map_dims}

    active_dims: list[tuple[str, symbolic.SymbolicType]] = []
    row_dims: list[tuple[str, symbolic.SymbolicType]] = []
    dropped_target_dims: set[int] = set()
    for param, extent in plan.map_dims:
        if param in mask_ids:
            active_dims.append((param, extent))
            continue
        referencing = [dim for dim, ids in enumerate(dim_ids) if param in ids]
        other_varying = all_varying - {param}
        plain = [
            dim
            for dim in referencing
            if dim not in dropped_target_dims
            and not dim_subscripts[dim]
            and not (dim_ids[dim] & other_varying)
            and value_is_injective_affine(write.dim_exprs[dim], param)
        ]
        if not plain or (len(referencing) > 1 and write.mask_expr is not None):
            active_dims.append((param, extent))
            continue
        dropped_target_dims.add(plain[0])
        if len(referencing) > 1:
            row_dims.append((param, extent))

    kept_target_dims = tuple(dim for dim in all_target_dims if dim not in dropped_target_dims)
    if not kept_target_dims:
        return plan.map_dims, all_target_dims, ()
    return tuple(active_dims), kept_target_dims, tuple(row_dims)


def compact_projected_layout(
    desc: data.Array, kept_target_dims: tuple[int, ...]
) -> tuple[list[symbolic.SymbolicType], symbolic.SymbolicType]:
    """Compute compact row-major strides and flat domain bound for ``kept_target_dims``."""
    if len(kept_target_dims) == len(desc.shape):
        return [desc.strides[dim] for dim in kept_target_dims], flat_index_bound(desc)
    compact_strides: list[symbolic.SymbolicType] = []
    stride: symbolic.SymbolicType = symbolic.pystr_to_symbolic(1)
    for dim in reversed(kept_target_dims):
        compact_strides.append(stride)
        stride = symbolic.simplify(stride * desc.shape[dim])
    compact_strides.reverse()
    return compact_strides, stride


def joint_scatter_key(
    plan: JointGuardPlan, loop: LoopRegion, write: JointScatterWrite
) -> tuple[str, symbolic.SymbolicType, symbolic.SymbolicType] | None:
    """Materialize the flat target slot ``loop`` writes on each iteration, and return it.

    The key array is what the existing one-dimensional conflict check then runs on: two entries are
    equal exactly when two iterations write the same element of ``write.target``. A masked-off
    iteration is sent to ``domain + k`` instead -- past every real slot and distinct per iteration,
    so it can collide with nothing, which is what "this iteration writes nothing" has to mean here.

    ``plan.map_dims`` names the map scopes the guard was hoisted out of. Crossed map parameters
    that only index a dedicated target dimension injectively are projected out (they cannot cause
    collisions), while any remaining crossed map scopes stay flattened into the key array. A row
    axis (see :func:`project_independent_map_dims`) is laid out outermost, so each of its values
    owns one contiguous row of the key.

    :returns: ``(key array name, exclusive bound on its values, row count)``, or ``None`` when the
              loop's trip count is not derivable.
    """
    sdfg = plan.host_sdfg
    # The key array holds one element per iteration, so a range without any must not count below zero
    trip = executed_trip_count(loop)
    if trip is None:
        return None
    init, lstride = loop_analysis.get_init_assignment(loop), loop_analysis.get_loop_stride(loop)
    desc = sdfg.arrays[write.target]
    active_map_dims, kept_target_dims, row_dims = project_independent_map_dims(plan, loop, write)
    key_strides, domain = compact_projected_layout(desc, kept_target_dims)
    rows = symbolic.pystr_to_symbolic(1)
    for param_name, extent in row_dims:
        rows = symbolic.simplify(rows * extent)
    active_map_dims = row_dims + active_map_dims

    entries = trip
    for param_name, extent in active_map_dims:
        entries = symbolic.simplify(entries * extent)
    key_name, key_desc = sdfg.add_array(
        f"_scatter_joint_key_{write.target}", [entries], dtypes.int64, transient=True, find_new_name=True
    )
    del key_desc
    parent = plan.host_region
    fill_state = parent.add_state_before(
        plan.anchor, f"_scatter_joint_key_fill_{key_name}", is_start_block=plan.anchor is parent.start_block
    )

    # Every index read becomes one tasklet connector, so the body stays pure arithmetic on scalars
    # and can be a Python tasklet (a C++ one is only allowed inside a library-node expansion).
    # Keyed by (array, per-dimension index expressions): an index array is read at its own rank,
    # so a rank-2 read carries two expressions and yields a rank-2 memlet below. Flattening them
    # into one string loses the split -- ``pystr_to_symbolic`` hands back a LIST for "i, j".
    conns: dict[tuple[str, tuple[str, ...]], str] = {}

    def to_connectors(expr: str) -> str:

        class Pull(ast.NodeTransformer):
            def visit_Subscript(self, node: ast.Subscript):
                self.generic_visit(node)
                if not (isinstance(node.value, ast.Name) and node.value.id in sdfg.arrays):
                    return node
                idx = node.slice
                if isinstance(idx, ast.Index):  # pragma: no cover -- legacy AST
                    idx = idx.value
                dims = idx.elts if isinstance(idx, ast.Tuple) else [idx]
                key = (node.value.id, tuple(astutils.unparse(d) for d in dims))
                return ast.Name(id=conns.setdefault(key, f"__ji{len(conns)}"), ctx=ast.Load())

        return astutils.unparse(Pull().visit(ast.parse(expr, mode="eval").body))

    linear = " + ".join(
        f"({to_connectors(write.dim_exprs[dim])}) * ({dim_stride})"
        for dim, dim_stride in zip(kept_target_dims, key_strides)
    )
    # One point per (active crossed map point, iteration), addressed row-major with the iteration
    # innermost. With nothing active this is just ``__jk``, the un-hoisted key.
    ranges = {param: f"0:{extent}" for param, extent in active_map_dims}
    ranges["__jk"] = f"0:{trip}"
    slot = symbolic.pystr_to_symbolic("__jk")
    span = trip
    for param, extent in reversed(active_map_dims):
        slot = slot + symbolic.pystr_to_symbolic(param) * span
        span = symbolic.simplify(span * extent)
    # A masked-off point still needs a slot of its own, past every real one.
    code = (
        f"__out = {linear}"
        if write.mask_expr is None
        else f"__out = ({linear}) if ({to_connectors(write.mask_expr)}) else ({domain} + {symbolic.symstr(slot)})"
    )

    # Scaffolding, not compute: flat and program-sized, so a K-dim tiling has nothing to say about
    # it. The guard's other pieces are already invisible to the vectorizer (library-node check,
    # C++ trap); this one is an ordinary Python map and needs the marker to say so.
    entry, exit_node = fill_state.add_map(f"scatter_joint_key_{key_name}{NO_VECTORIZE_MARKER}", ranges)
    tasklet = fill_state.add_tasklet(
        f"scatter_joint_key_{key_name}", dict.fromkeys(conns.values()), {"__out": None}, code
    )
    # ``__jk`` counts iterations; the index expressions are written in the loop variable.
    iteration = symbolic.pystr_to_symbolic(f"({init}) + __jk * ({lstride})")
    loop_sym = symbolic.pystr_to_symbolic(loop.loop_variable)
    for (arr, idx_exprs), conn in conns.items():
        at = [symbolic.pystr_to_symbolic(e).subs({loop_sym: iteration}) for e in idx_exprs]
        fill_state.add_memlet_path(
            replicate_read(sdfg, loop, fill_state, arr),
            entry,
            tasklet,
            dst_conn=conn,
            memlet=mm.Memlet(data=arr, subset=subsets.Range([(a, a, 1) for a in at])),
        )
    fill_state.add_memlet_path(
        tasklet,
        exit_node,
        fill_state.add_write(key_name),
        src_conn="__out",
        memlet=mm.Memlet(data=key_name, subset=subsets.Range([(slot, slot, 1)])),
    )

    return key_name, (domain if write.mask_expr is None else symbolic.simplify(domain + entries)), rows


def guard_joint_scatter_write(root: SDFG, loop: LoopRegion, write: JointScatterWrite) -> str | None:
    """Key ``write`` across all of its dimensions and splice a conflict check in before it runs.

    The guard sits between the key fill and the guarded block rather than at the earliest point the
    key is defined: the key is rebuilt on every pass through an enclosing loop (mandelbrot2
    recomputes it each round of its ``while``), so a guard hoisted to the definition would check a
    stale key. How far out "before it runs" is comes from :func:`joint_guard_plan`.

    :param root: the top-level SDFG the loop is somewhere inside; the plan resolves the rest.
    :returns: The duplicate-count symbol, or ``None`` when the write has no plan or no key.
    """
    plan = joint_guard_plan(root, loop, write)
    if plan is None:
        return None
    built = joint_scatter_key(plan, loop, write)
    if built is None:
        return None
    key_name, bound, rows = built
    parent, anchor = plan.host_region, plan.anchor
    check_state, trap_state, count_name, trap_sym = build_guard_states(
        plan.host_sdfg, key_name, emit_trap=False, region=parent, domain=bound, rows=rows
    )
    # ``joint_scatter_key`` already put the fill immediately before ``anchor``, so the order is
    # fill -> check -> anchor.
    splice_guard_before(parent, anchor, check_state, trap_state, count_name, trap_sym)
    return trap_sym


def splice_guard_before(
    parent: ControlFlowRegion,
    anchor: ControlFlowBlock,
    check_state: SDFGState,
    trap_state: SDFGState | None,
    count_name: str,
    trap_sym: str,
) -> None:
    """Route every edge into ``anchor`` through ``check -> [trap]``, binding the count to ``trap_sym``."""
    # ``check_state`` is already in ``parent`` as a detached node; if ``anchor`` has a back-edge,
    # ``check_state`` is temporarily the sole source node so ``parent.start_block`` would return it
    # instead of the pinned start block ``build_guard_states`` preserved.
    if (
        parent.start_block is check_state
        and parent._start_block is not None
        and 0 <= parent._start_block < parent.number_of_nodes()
    ):
        was_start = parent.node(parent._start_block) is anchor
    else:
        was_start = parent.start_block is anchor
    for e in list(parent.in_edges(anchor)):
        parent.remove_edge(e)
        parent.add_edge(e.src, check_state, e.data)
    if trap_state is None:
        parent.add_edge(check_state, anchor, dace.InterstateEdge(assignments={trap_sym: count_name}))
    else:
        parent.add_edge(check_state, trap_state, dace.InterstateEdge(assignments={trap_sym: count_name}))
        parent.add_edge(trap_state, anchor, dace.InterstateEdge())
    if was_start:
        parent.start_block = parent.node_id(check_state)


class IndexSite(NamedTuple):
    """Where the values of a scatter's index array are checked: right before ``anchor``, on ``window`` of the array
    ``name`` of its SDFG (``None``: all of it). Without an ``anchor`` a guard hoisted to the definition is in time."""

    anchor: ControlFlowBlock | None
    name: str
    window: ScatterIndexSlice | None


def index_site(
    root: SDFG, loop: LoopRegion, idx_name: str, window: ScatterIndexSlice | None, targets: Iterable[str] = ()
) -> IndexSite | None:
    """Where to check ``window`` of the index array ``idx_name`` of ``loop``'s SDFG. The array is followed outwards
    through the connectors that pass it in, under the name it has in each SDFG, to the innermost one where it is
    rebuilt around the scatter. Right before ``loop`` is always in time: the site of an array that no connector passes
    in, that an enclosing SDFG names differently, or whose window there each map iteration has for itself, and of a
    transient that scatters into one of ``targets`` that is a transient too (:func:`scratch_scatter`). ``None`` when
    neither place has every element to compare written on every path to it (:func:`holds_index`)."""
    here = IndexSite(loop, idx_name, window)
    for site in (outermost_site(root, loop, here, targets), here):
        if holds_index(root, loop, site):
            return site
    return None


def holds_index(root: SDFG, loop: LoopRegion, site: IndexSite) -> bool:
    """Whether every element the check at ``site`` compares is written on every path to it. A check anywhere else would
    read what the heap held: wrong conflicts, or a tag buffer sized by a random value."""
    if site.anchor is None:
        desc = root.arrays[site.name]
        sliced = site.window if len(desc.shape) > 1 else None
        host = root if sliced is None else slice_region(root, loop, site.name, sliced)
        return guard_region(host.sdfg, host, site.name, guard_window(host.sdfg.arrays[site.name], sliced)) is not None
    if site.anchor is loop and site.window is not None and reads_every_iteration(loop, site.name):
        return True  # the loop reads the same elements itself
    anchor, name, window = site
    while True:
        sdfg = anchor.sdfg
        definitions = index_definitions(sdfg, name)
        if definitions is None:
            return True
        # The writes of a state that holds the scatter's map are split off in front of the check
        split = isinstance(anchor, SDFGState)
        written = definitions.through(anchor) if split else definitions.before(anchor)
        if definitions.accesses.covered(list(written.values()), guard_window(sdfg.arrays[name], window)):
            return True
        # A connector may bring the elements in written
        source = passed_array(sdfg, name) if sdfg is not root else None
        if source is None:
            return False
        window = window_outside(sdfg, window)
        if window is None and len(sdfg.arrays[name].shape) != 1:
            return False
        anchor, name = sdfg.parent, source


def reads_every_iteration(loop: LoopRegion, name: str) -> bool:
    """Whether every iteration of ``loop`` reads ``name``: outside every branch, and no jump leaves the body early."""
    if any(isinstance(b, (BreakBlock, ContinueBlock, ReturnBlock)) for b in loop.all_control_flow_blocks()):
        return False
    if any(loop.out_degree(b) > 1 for b in loop.nodes()):
        return False
    if any(m.data == name for e in loop.edges() for m in e.data.get_read_memlets(loop.sdfg.arrays)):
        return True
    return any(
        not e.data.is_empty() and not e.data.dynamic
        for state in loop.nodes()
        if isinstance(state, SDFGState)
        for node in state.data_nodes()
        if node.data == name
        for e in state.out_edges(node)
    )


def outermost_site(root: SDFG, loop: LoopRegion, here: IndexSite, targets: Iterable[str]) -> IndexSite:
    """The site :func:`index_site` finds outwards from ``here``, by where the array is rebuilt alone."""
    idx_name, window = here.name, here.window
    site, anchor, name = here, loop, idx_name
    while not rebuilt_around(anchor, name):
        inner = anchor.sdfg
        if inner is root:
            # A hoisted guard and its dispatchers know the array by one name
            hoisted = name == idx_name and not scratch_scatter(loop.sdfg, idx_name, set(targets))
            return IndexSite(None, name, here.window) if hoisted else here
        source = passed_array(inner, name)
        if source is None:
            return here
        anchor, name = inner.parent, source
        window = window_outside(inner, window)
        # Of a one-dimensional array all elements can be checked instead
        all_of_it = window is None and len(anchor.sdfg.arrays[name].shape) == 1
        site = IndexSite(anchor, name, window) if window is not None or all_of_it else here
    return site


def checked_in_a_map(root: SDFG, loop: LoopRegion) -> bool:
    """Whether an index array of ``loop`` can only be checked inside a map around it (:func:`index_site`)."""
    for name, (targets, window) in _scatter_idx_targets_for_loop(loop, loop.sdfg, window_1d=True).items():
        one_dimensional = len(loop.sdfg.arrays[name].shape) == 1
        site = index_site(root, loop, name, window, targets if one_dimensional else ())
        if site is not None and site.anchor is not None and in_a_map(site.anchor.sdfg, root):
            return True
    return False


def in_a_map(sdfg: SDFG, root: SDFG) -> bool:
    """Whether a scope of a state between ``sdfg`` and ``root`` holds ``sdfg``."""
    while sdfg is not root:
        if sdfg.parent.entry_node(sdfg.parent_nsdfg_node) is not None:
            return True
        sdfg = sdfg.parent_sdfg
    return False


def rebuilt_around(anchor: ControlFlowBlock, idx_name: str) -> bool:
    """Whether a loop enclosing ``anchor`` or a block after it writes ``idx_name``: a hoisted guard would run too late."""
    enclosing = set()
    block, region = anchor, anchor.parent_graph
    while True:
        enclosing.update(b for b in region.bfs_nodes(block) if b is not block)
        if isinstance(region, SDFG):
            break
        enclosing.add(region)
        block, region = region, region.parent_graph
    for state in region.states():
        if not any(n.data == idx_name and is_written(state, n) for n in state.data_nodes()):
            continue
        held = state
        while not isinstance(held, SDFG):
            if held in enclosing:
                return True
            held = held.parent_graph
    return False


def passed_array(inner: SDFG, name: str) -> str | None:
    """The array of the enclosing SDFG that a connector passes into ``inner`` as ``name``. ``None`` for a transient, and
    for an input that is not that array as a whole: a view, a value computed in the map, or a connector of another
    shape or other strides."""
    if inner.arrays[name].transient:
        return None
    state = inner.parent
    edges = list(state.in_edges_by_connector(inner.parent_nsdfg_node, name))
    if len(edges) != 1 or edges[0].data.is_empty():
        return None
    source = state.memlet_path(edges[0])[0].src
    if not isinstance(source, nodes.AccessNode) or edges[0].data.data != source.data:
        return None
    desc = state.sdfg.arrays[source.data]
    # An index inside names the same element outside only while both describe one container: its shape and strides
    whole = inner.arrays[name].is_equivalent(desc, symbol_mapping=inner.parent_nsdfg_node.symbol_mapping)
    return source.data if type(desc) is data.Array and whole else None


def window_outside(inner: SDFG, window: ScatterIndexSlice | None) -> ScatterIndexSlice | None:
    """``window`` in the symbols of the SDFG around ``inner``, whose connectors describe the whole container. ``None``
    when a bound of it is computed inside ``inner`` or differs between the iterations of a map around it."""
    scopes = map_scope_chain(inner.parent, inner.parent_nsdfg_node)
    if window is None or scopes is None:
        return None
    moving = {param for entry in scopes for param in (*entry.map.params, *entry.in_connectors)}
    assigned = interstate_bound_names(inner)
    mapping = {str(k): symbolic.pystr_to_symbolic(v) for k, v in inner.parent_nsdfg_node.symbol_mapping.items()}

    def outside(expression: str) -> str | None:
        inside = symbolic.pystr_to_symbolic(expression)
        names = symbolic.symlist(inside)
        if any(name not in mapping or name in assigned for name in names):
            return None
        found = inside.subs({symbol: mapping[name] for name, symbol in names.items()}, simultaneous=True)
        return None if moving & set(symbolic.symlist(found)) else str(found)

    bounds = [outside(expression) for expression in (window.offset, window.extent, window.stride)]
    fixed = {d: outside(expression) for d, expression in window.fixed.items()}
    if None in bounds or None in fixed.values():
        return None
    offset, extent, stride = bounds
    return ScatterIndexSlice(dim=window.dim, offset=offset, extent=extent, stride=stride, fixed=fixed)


def writes_own_index(loop: LoopRegion, owner_sdfg: SDFG) -> bool:
    """Whether ``loop`` writes an index array it scatters through: no check ahead of it sees the values it reads."""
    indices = _scatter_idx_arrays_for_loop(loop, owner_sdfg)
    return any(
        isinstance(node, nodes.AccessNode) and node.data in indices and is_written(parent, node)
        for node, parent in loop.all_nodes_recursive()
    )


def _collect_indirect_bindings(region: LoopRegion, sdfg: SDFG) -> dict[str, tuple[str, list[ast.AST]]]:
    """Map each symbol bound by ``region``'s interstate edges to its source data
    array plus per-dimension subscript AST nodes, when the binding is of the
    form ``sym := arr[f(loop_var)]``.

    Conservative: only a bare index-array subscript ``arr[<expr>]`` whose index
    ``<expr>`` references the loop variable is recognised (see
    :func:`_resolve_indirect_source`) -- the bare ``arr[loop_var]`` and the
    strided ``arr[c*loop_var + d]``. Non-subscript compound expressions like
    ``arr[loop_var] + 1`` are skipped; they do not arise from the DaCe Python
    frontend's scatter lowering, and extending the recognition surface risks
    misclassifying non-scatter interstate computations.
    """
    loop_var = region.loop_variable
    # A scalar the body fills from ``arr[f(loop_var)]`` binds like the symbol it was demoted from.
    staged = loop_guard_values(sdfg, region)
    bindings: dict[str, tuple[str, list[ast.AST]]] = {}
    for name, value in staged.items():
        resolved = _resolve_indirect_source(value, loop_var, sdfg)
        if resolved is not None:
            bindings[name] = resolved
    for e in region.all_interstate_edges():
        for lhs, rhs in (e.data.assignments or {}).items():
            resolved = _resolve_indirect_source(staged.get(str(rhs), rhs), loop_var, sdfg)
            if resolved is not None:
                bindings[lhs] = resolved
    return bindings


def chained_bindings(
    region: LoopRegion, sdfg: SDFG, bindings: dict[str, tuple[str, list[ast.AST]]]
) -> dict[str, tuple[str, str]]:
    """``sym -> (outer, inner)`` for each ``sym := outer[inner]`` of ``region``'s interstate edges where ``outer`` is a
    1-D array and ``inner`` a symbol ``bindings`` binds to ``idx[f(loop_var)]``, read through an injective affine
    index (vloc_psi_k_acc's ``psic[nl[igk[i]]]``, vexx's ``nl[igk_j - 1]``): the slot is injective when ``idx`` is over the loop and ``outer`` is over all of it."""
    chained: dict[str, tuple[str, str]] = {}
    varying = loop_varying_symbols(region)
    for e in region.all_interstate_edges():
        for lhs, rhs in (e.data.assignments or {}).items():
            if lhs in bindings:
                continue
            try:
                tree = ast.parse(str(rhs), mode="eval").body
            except (SyntaxError, ValueError, TypeError):
                continue
            while isinstance(tree, ast.Call) and not tree.keywords and len(tree.args) == 1:
                tree = tree.args[0]  # a cast around the read
            if not (isinstance(tree, ast.Subscript) and isinstance(tree.value, ast.Name)):
                continue
            desc = sdfg.arrays.get(tree.value.id)
            if not isinstance(desc, data.Array) or len(desc.shape) != 1:
                continue
            # The inner index may be shifted or scaled (Fortran's ``nl(igk(j))`` lowers to ``nl[igk_j - 1]``): an
            # injective affine map of a distinct value stays distinct, if nothing else in it changes per iteration.
            names = {n.id for n in ast.walk(tree.slice) if isinstance(n, ast.Name)}
            inner = sorted(names & bindings.keys())
            if len(inner) != 1 or not names.isdisjoint(varying - {inner[0]}):
                continue
            if value_is_injective_affine(astutils.unparse(tree.slice), inner[0]):
                chained[lhs] = (tree.value.id, inner[0])
    return chained


def owning_sdfg(root: SDFG, loop: LoopRegion) -> SDFG:
    """Walk the SDFG tree to find the SDFG that owns ``loop``. Used so
    ``LoopToMap.apply`` reads / writes the correct arrays table on nested
    SDFGs.
    """
    for sd in root.all_sdfgs_recursive():
        if loop in list(sd.all_control_flow_regions()):
            return sd
    return root  # defensive fallback


def pass_symbol_down_to(inner: SDFG, name: str) -> None:
    """Forward the symbol ``name`` unrenamed to ``inner`` from the innermost SDFG around it, or ``inner`` itself, whose
    interstate edges bind it.

    A nested SDFG only sees a symbol of an enclosing SDFG through its ``symbol_mapping``, so each level on the way down
    declares it and maps it to the same name one level up.
    """
    below: list[SDFG] = []
    outer = inner
    while not any(name in edge.data.assignments for edge in outer.all_interstate_edges()):
        below.append(outer)
        outer = required(outer.parent_sdfg)
    for current in below:
        if name not in current.symbols:
            current.add_symbol(name, outer.symbols[name])
        current.parent_nsdfg_node.symbol_mapping[name] = symbolic.pystr_to_symbolic(name)


def slice_region(root: SDFG, loop: LoopRegion, idx_name: str, index_slice: ScatterIndexSlice) -> ControlFlowRegion:
    """The region a hoisted guard of a window of ``idx_name`` goes into: the outermost one with its symbols, unless the
    SDFG there does not have the array."""
    owner = owning_sdfg(root, loop)
    region = _hoist_slice_region(root, owner, index_slice)
    return region if idx_name in region.sdfg.arrays else owner


def _hoist_slice_region(sdfg: SDFG, owner_sdfg: SDFG, index_slice: ScatterIndexSlice):
    """Return the control-flow region a sliced guard's STATES should be placed into.

    Placing them at ``owner_sdfg`` (the loop's own immediate owning sdfg) is always valid but
    turns a LoopToMap-produced single-state wrapper multi-state, which blocks a later
    ``InlineSDFG``/``InlineMultistateSDFG`` + ``MapCollapse`` pass from fusing the surrounding
    map nest (the wrapper is no longer a trivial pass-through). Hoisting past that boundary is
    safe exactly when the region hoisted to still natively defines every symbol
    ``index_slice.fixed`` references -- not merely forwards it through a NestedSDFG's
    ``symbol_mapping`` the way ``owner_sdfg`` does.

    :param sdfg: The root SDFG (searched top-down so the outermost match wins).
    :param owner_sdfg: ``loop``'s own immediate owning sdfg -- the un-hoisted fallback.
    :param index_slice: The slice whose ``fixed`` expressions must remain resolvable.
    :returns: The outermost ``LoopRegion`` whose own loop variable appears in
              ``index_slice.fixed``, or ``owner_sdfg`` when none is found.
    """
    free: set[str] = set()
    for expr in index_slice.fixed.values():
        free |= {str(s) for s in symbolic.pystr_to_symbolic(expr).free_symbols}
    if not free:
        return owner_sdfg
    # A slice of program symbols alone holds everywhere: its guard runs once at the entry, not once per iteration
    # of whatever map encloses the scatter (vloc_psi_k_acc's igk_k[current_k - 1, :n] per band)
    window = set(free)
    for expr in (index_slice.offset, index_slice.extent):
        window |= {str(s) for s in symbolic.pystr_to_symbolic(expr).free_symbols}
    assigned = {lhs for edge in sdfg.all_interstate_edges() for lhs in edge.data.assignments}
    if window <= set(sdfg.symbols) - assigned:
        return sdfg
    for sd in sdfg.all_sdfgs_recursive():
        for region in sd.all_control_flow_regions():
            if isinstance(region, LoopRegion) and region.loop_variable in free:
                return region
    return owner_sdfg


def _subscript_dims(idx) -> list[ast.AST]:
    """Split a subscript's (already ``ast.Index``-unwrapped) ``.slice`` into one AST node per
    dimension: the elements of an ``ast.Tuple`` for ``arr[a, b]``, else the single node itself.
    """
    return list(idx.elts) if isinstance(idx, ast.Tuple) else [idx]


def _resolve_indirect_source(rhs_str: str, loop_var: str, sdfg: SDFG) -> tuple[str, list[ast.AST]] | None:
    """Return ``(arr, dim_nodes)`` if ``rhs_str`` is ``arr[f(loop_var)]`` (``arr`` a data
    descriptor in ``sdfg`` and the index a function of ``loop_var``); ``None`` otherwise.
    ``dim_nodes`` is one AST node per subscript dimension (see :func:`_subscript_dims`).

    The index ``f(loop_var)`` may be the bare loop variable (``arr[loop_var]``,
    unit-stride scatters) or any expression referencing it (``arr[c*loop_var +
    d]``, symbolic-stride scatters such as ``ip[SSYM*i]``). Requiring the loop
    variable to appear keeps loop-invariant indices (not per-iteration scatters)
    out.
    """
    try:
        tree = ast.parse(str(rhs_str), mode="eval").body
    except (SyntaxError, ValueError, TypeError):
        return None
    if not isinstance(tree, ast.Subscript):
        return None
    if not isinstance(tree.value, ast.Name):
        return None
    arr = tree.value.id
    if arr not in sdfg.arrays:
        return None
    idx = tree.slice
    # Python <3.9 wraps the slice in ast.Index; unwrap.
    if isinstance(idx, ast.Index):  # pragma: no cover -- legacy AST
        idx = idx.value
    if loop_var not in {n.id for n in ast.walk(idx) if isinstance(n, ast.Name)}:
        return None
    return arr, _subscript_dims(idx)


def _inline_indirect_idx_arrays(subset, loop_var: str, sdfg: SDFG) -> dict[str, list[ast.AST]]:
    """Data-array names inline-subscripted inside a memlet ``subset`` with an
    index referencing ``loop_var`` -- the ``out[idx[f(i)]]`` form where the index
    array ``idx`` is embedded directly in the write subset rather than bound on an
    interstate edge.

    :param subset: A memlet subset (its ``str`` is parsed for ``idx[...]`` nodes).
    :param loop_var: The loop variable that a genuine scatter index must reference.
    :param sdfg: The SDFG whose ``arrays`` table qualifies the subscript bases.
    :returns: ``{index-array name: per-dimension subscript AST nodes}`` (empty if none).
    """
    arrays: dict[str, list[ast.AST]] = {}
    try:
        tree = ast.parse(str(subset), mode="eval").body
    except (SyntaxError, ValueError, TypeError):
        return arrays
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)):
            continue
        arr = node.value.id
        if arr not in sdfg.arrays:
            continue
        idx = node.slice
        if isinstance(idx, ast.Index):  # pragma: no cover -- legacy AST
            idx = idx.value
        if loop_var in {n.id for n in ast.walk(idx) if isinstance(n, ast.Name)}:
            arrays.setdefault(arr, _subscript_dims(idx))
    return arrays


def _tasklet_indexed_write(
    state: SDFGState, edge: MultiConnectorEdge[mm.Memlet], loop_var: str, sdfg: SDFG
) -> dict[str, list[ast.AST]]:
    """``{index array: subscript}`` when ``edge`` leaves a tasklet that writes ``out[conn] = ...``, ``conn`` an input
    fed by an integer array read at ``[f(loop_var)]``."""
    tasklet = edge.src
    if not isinstance(tasklet, nodes.Tasklet) or tasklet.language is not dtypes.Language.Python:
        return {}
    code = tasklet.code.code
    statements = code if isinstance(code, list) else []
    connectors: set[str] = set()
    for statement in statements:
        for target in statement.targets if isinstance(statement, ast.Assign) else []:
            if isinstance(target, ast.Subscript) and getattr(target.value, "id", None) == edge.src_conn:
                connectors |= {n.id for n in ast.walk(target.slice) if isinstance(n, ast.Name)}
    arrays: dict[str, list[ast.AST]] = {}
    for read in state.in_edges(tasklet):
        desc = sdfg.arrays.get(read.data.data) if not read.data.is_empty() else None
        if read.dst_conn not in connectors or not isinstance(desc, data.Array) or not is_integer_dtype(desc.dtype):
            continue
        if loop_var in {str(sym) for sym in read.data.subset.free_symbols}:
            arrays[read.data.data] = _subscript_dims(ast.parse(str(read.data.subset), mode="eval").body)
    return arrays


def _nested_dynamic_scatter_idx_arrays(
    state: SDFGState, sdfg: SDFG, region: LoopRegion
) -> dict[str, dict[str, subsets.Range | None]]:
    """Integer index-array names driving a nested-SDFG data-dependent write in ``state``.

    Matches the shape a ``dace.map`` scatter (``dst[idx[i]] = ...``) lowers to: a
    ``NestedSDFG`` writes a non-transient array with a memlet whose accessed
    volume is smaller than the subset it spans (a single element scattered into a
    whole-array range). The write index lives inside the nested SDFG; this traces
    it back through the nested SDFG's input connectors to the outer integer array
    read at ``[f(loop_var)]`` and returns that array (the one whose distinctness
    the guard must check).

    :param state: The loop-body state to scan.
    :param sdfg: The SDFG owning ``state``'s arrays.
    :param region: The loop whose variable the index read must reference.
    :returns: ``{index array name: {array scattered into: its slot (:func:`nested_write_slot`)}}``.
    """
    loop_var = region.loop_variable
    arrays: dict[str, dict[str, subsets.Range | None]] = {}
    for node in state.data_nodes():
        desc = sdfg.arrays.get(node.data)
        if desc is None or desc.transient:
            continue
        for e in state.in_edges(node):
            m = e.data
            if m is None or m.subset is None or not isinstance(e.src, nodes.NestedSDFG):
                continue
            # Data-dependent write: fewer accesses (volume) than the subset spans.
            if m.volume == m.subset.num_elements():
                continue
            # An accumulation is collision-safe by construction; the WCR may sit on either side
            # of the connector (see :func:`nested_write_is_accumulation`).
            if not indirect_write_needs_injectivity(m) or nested_write_is_accumulation(e.src, e.src_conn):
                continue
            idx_conns = _write_index_input_connectors(e.src, e.src_conn)
            for ie in state.in_edges(e.src):
                if ie.dst_conn not in idx_conns or not isinstance(ie.src, nodes.AccessNode):
                    continue
                src_desc = sdfg.arrays.get(ie.src.data)
                if (
                    src_desc is None
                    or src_desc.transient
                    or not isinstance(src_desc, data.Array)
                    or not is_integer_dtype(src_desc.dtype)
                ):
                    continue
                if ie.data is None or ie.data.subset is None:
                    continue
                if loop_var in {str(sym) for sym in ie.data.subset.free_symbols}:
                    slot = nested_write_slot(e.src, e.src_conn, ie.dst_conn, region, sdfg)
                    targets = arrays.setdefault(ie.src.data, {})
                    if node.data in targets and str(targets[node.data]) != str(slot):
                        slot = None
                    targets[node.data] = slot
    return arrays


def nested_write_slot(
    node: nodes.NestedSDFG, out_conn: str, idx_conn: str, region: LoopRegion, sdfg: SDFG
) -> subsets.Range | None:
    """The one slot the nest ``node`` writes through ``out_conn``, in ``sdfg``'s terms, with the value loaded from
    ``idx_conn`` named :data:`SLOT_VALUE`; a check of that array's values decides the scatter only for such a slot.

    :returns: ``None`` unless every write is at the same point, each dimension that reads the value is ``a*value + b``
        with ``b`` fixed over ``region``, and the value is read at a new element every iteration.
    """
    out_shift = connector_shift(node, out_conn)
    idx_shift = connector_shift(node, idx_conn)
    if out_shift is None or idx_shift is None or len(idx_shift) != 1:
        return None
    mapping = {str(name): symbolic.pystr_to_symbolic(str(value)) for name, value in node.symbol_mapping.items()}

    def outside(expression: symbolic.SymbolicType) -> symbolic.SymbolicType | None:
        if not all(str(sym) in mapping or str(sym) == SLOT_VALUE for sym in expression.free_symbols):
            return None
        return expression.subs({sym: mapping[str(sym)] for sym in expression.free_symbols if str(sym) in mapping})

    loaded: dict[str, ast.AST] = {}
    for edge in node.sdfg.all_interstate_edges():
        for name, text in edge.data.assignments.items():
            tree = ast.parse(str(text), mode="eval").body
            if isinstance(tree, ast.Subscript) and getattr(tree.value, "id", None) == idx_conn:
                loaded[name] = tree.slice

    reads: list[ast.AST] = []
    slots: dict[str, subsets.Range] = {}
    for state in node.sdfg.states():
        for access in state.data_nodes():
            if access.data != out_conn:
                continue
            for edge in state.in_edges(access):
                if edge.data.is_empty():
                    continue
                dims = []
                for (begin, end, _), shift in zip(edge.data.get_dst_subset(edge, state).ndrange(), out_shift):
                    text = str(begin)
                    free = {str(sym) for sym in symbolic.pystr_to_symbolic(begin).free_symbols}
                    reads += [loaded[name] for name in sorted(free & loaded.keys())]
                    inline = inline_index_slot(text, idx_conn, SLOT_VALUE)
                    if inline is not None:
                        reads += [
                            sub.slice
                            for sub in ast.walk(ast.parse(text, mode="eval"))
                            if isinstance(sub, ast.Subscript) and getattr(sub.value, "id", None) == idx_conn
                        ]
                        text = inline
                    value = symbolic.pystr_to_symbolic(text)
                    value = value.subs(
                        {sym: symbolic.symbol(SLOT_VALUE) for sym in value.free_symbols if str(sym) in loaded}
                    )
                    value = outside(value)
                    if value is None or begin != end:
                        return None
                    dims.append((value + shift, value + shift, 1))
                slot = subsets.Range(dims)
                slots[str(slot)] = slot
    if len(slots) != 1 or not reads or len({astutils.unparse(read) for read in reads}) != 1:
        return None
    index = outside(symbolic.pystr_to_symbolic(astutils.unparse(reads[0])))
    if index is None:
        return None
    if not index_read_injective(ast.parse(str(index + idx_shift[0]), mode="eval").body, region):
        return None
    slot = next(iter(slots.values()))
    if not any(SLOT_VALUE in {str(sym) for sym in begin.free_symbols} for begin, _, _ in slot.ndrange()):
        return None
    return slot if slot_follows_index(slot, {SLOT_VALUE}, region) else None


def _write_index_input_connectors(nsdfg_node: nodes.NestedSDFG, out_conn: str) -> set[str]:
    """Input-connector names of ``nsdfg_node`` that appear in the subset writing
    the output array ``out_conn`` inside the nested SDFG -- i.e. the connectors
    that carry the data-dependent write index.
    """
    in_conns = set(nsdfg_node.in_connectors.keys())
    idx_conns: set[str] = set()
    index_symbols: set[str] = set()
    for st in nsdfg_node.sdfg.states():
        for dn in st.data_nodes():
            if dn.data != out_conn:
                continue
            for e in st.in_edges(dn):
                if e.data is None or e.data.subset is None:
                    continue
                names = {str(sym) for sym in e.data.subset.free_symbols}
                idx_conns |= names & in_conns
                index_symbols |= names - in_conns
    # A connector that is the whole outer array (No-View) is read on an interstate edge, ``k := idx[i]``, and the
    # write subset names ``k``.
    for edge in nsdfg_node.sdfg.all_interstate_edges():
        for lhs, rhs in edge.data.assignments.items():
            if lhs not in index_symbols:
                continue
            try:
                tree = ast.parse(str(rhs), mode="eval").body
            except SyntaxError:
                continue
            if isinstance(tree, ast.Subscript) and isinstance(tree.value, ast.Name) and tree.value.id in in_conns:
                idx_conns.add(tree.value.id)
    return idx_conns


def row_guard_source(sdfg: SDFG, loop: LoopRegion, idx_name: str) -> str | None:
    """The two-dimensional integer input of ``sdfg`` that nothing writes and of which ``idx_name``, read by ``loop``,
    is a whole copy of one row (:func:`~dace.transformation.passes.analysis.array_facts.row_copy_source`)."""
    from dace.libraries.sort.nodes.helpers import is_integer_dtype

    source = array_facts.row_copy_source(loop, idx_name, sdfg.arrays[idx_name])
    desc = sdfg.arrays.get(source) if source is not None else None
    if desc is None or desc.transient or len(desc.shape) != 2 or not is_integer_dtype(desc.dtype):
        return None
    return source if read_only_outward(sdfg, source) else None


def guard_meaning(symbols: list[str], fact: str) -> str:
    """What the scatter guard's ``symbols`` are, for the class lines of the two arms they decide."""
    which = symbols[0] if len(symbols) == 1 else f"each of {', '.join(symbols)}"
    return f", where {which} is 1 when {fact}, as the scatter conflict check above sets it"


def joint_guard_premises(
    root: SDFG, owner: SDFG, loop: LoopRegion, guarded: Iterable[tuple[LoopRegion, JointScatterWrite]]
) -> list[tuple[str, symbolic.Premise]]:
    """The data facts the joint checks of ``guarded`` establish for ``loop`` inside the parallel arm."""
    init = loop_analysis.get_init_assignment(loop)
    end = loop_analysis.get_loop_end(loop)
    stride = loop_analysis.get_loop_stride(loop)
    if init is None or end is None or stride is None or symbolic.simplify(init) != 0 or symbolic.simplify(stride) != 1:
        return []
    premises = []
    for other, write in guarded:
        if other is not loop or write.mask_expr is not None or len(write.dim_exprs) != 2:
            continue
        plan = joint_guard_plan(root, loop, write)
        if plan is None or plan.map_dims:
            continue
        arrays = []
        indices = []
        for expr in write.dim_exprs:
            try:
                node = ast.parse(expr, mode="eval").body
            except (SyntaxError, ValueError):
                break
            if not (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)):
                break
            arrays.append(node.value.id)
            indices.append(astutils.unparse(node.slice))
        else:
            if len(set(arrays)) != 2 or indices[0] != indices[1] or indices[0] != loop.loop_variable:
                continue
            descs = [owner.arrays.get(name) for name in arrays]
            if any(desc is None or len(desc.shape) != 1 for desc in descs):
                continue
            end_expr = symbolic.pystr_to_symbolic(str(end))
            if any(
                symbolic.simplify(end_expr + 1 - symbolic.pystr_to_symbolic(str(desc.shape[0]))) != 0 for desc in descs
            ):
                continue
            fact = symbolic.Premise(symbolic.FactKind.DISTINCT, group=symbolic.DistinctGroup.COLOR, segments=arrays[1])
            if (arrays[0], fact) not in premises:
                premises.append((arrays[0], fact))
    return premises


def index_guard_premises(loop: LoopRegion, owner: SDFG, dup_count_syms: dict) -> list[tuple[str, symbolic.Premise]]:
    """The data facts the full-array duplicate checks of ``loop`` establish inside its parallel arm."""
    found = []
    for idx_name in sorted(_scatter_idx_arrays_for_loop(loop, owner)):
        if idx_name not in dup_count_syms:
            continue
        desc = owner.arrays.get(idx_name)
        if desc is None or len(desc.shape) != 1:
            continue
        found.append((idx_name, symbolic.Premise(symbolic.FactKind.DISTINCT)))
    return found


def _wrap_loop_in_dispatcher(
    parent,
    loop: LoopRegion,
    condition_expr: str,
    targets: frozenset[str],
    block: ControlFlowBlock | None = None,
    meaning: str = "",
    premises: Iterable[tuple[str, symbolic.Premise]] = (),
) -> None:
    """Replace ``loop`` in ``parent`` with a ``ConditionalBlock`` that picks
    between a sequential clone (taken when ``condition_expr`` is true -- the
    "collision detected, fall back" branch) and a parallelised lift of the
    original loop (taken otherwise).

    The clone is a deep copy of the LoopRegion so the sequential branch keeps
    the original semantics regardless of what ``LoopToMap`` does on the other
    branch. The ConditionalBlock is spliced in at ``loop``'s former position;
    the parent's edges to/from ``loop`` are redirected to the new block.

    :param parent: The ``ControlFlowRegion`` that holds ``loop`` as one of its
        nodes. Must support ``add_node``/``remove_node``/``add_edge``.
    :param loop: The scatter loop to wrap. Must be in ``parent.nodes()``.
    :param condition_expr: The guard expression (e.g. ``"__dup_count > 0"``)
        for the ``True`` branch (sequential clone). The ``False`` branch is
        unguarded.
    :param targets: The containers the check keeps the slots of distinct. When ``loop`` only
        read-modify-writes them (``A[idx[i]] += v``), the clone is left unpinned: the accumulator
        passes make it the reduction it is, so the fallback is the parallel reduction.
    :param block: The block of ``parent`` to clone and dispatch on, when it is not ``loop`` itself
        but a state holding the map nest ``loop`` sits in (a guard hoisted out of a trivial map
        wrapper, see :func:`joint_guard_plan`). ``loop`` is still the one lifted and pinned.
    :param meaning: What the guard's symbols are (:func:`guard_meaning`), for the arms' class lines.
    :param premises: The data facts the check establishes inside the parallel arm (``source=CHECKED``).
    """
    block = loop if block is None else block
    if block not in parent.nodes():
        return
    reduces = updates_only(loop, targets)

    # Pin the fallback so no later parallelizer re-lifts it, and so a parallelism
    # counter can treat this guarded region as fully parallel (the pinned clone is
    # the collision fallback, not a genuinely-sequential loop) -- same marker the
    # specialize-family fallbacks carry (loop_specialization.py). The pin goes on
    # ``loop``'s image in the copy, when ``loop`` sits inside ``block``.
    memo: dict[int, object] = {}
    sequential_clone = copy.deepcopy(block, memo)
    loop_clone = memo.get(id(loop))
    if isinstance(loop_clone, LoopRegion):
        loop_clone.pinned_by = "" if reduces else SCATTER_FALLBACK_PIN
    sequential_clone.label = block.label + "_seq_fallback"
    if isinstance(sequential_clone, SDFGState):
        # A copied state's nested sdfgs cannot find the sdfg above them on their own.
        for node in sequential_clone.nodes():
            if isinstance(node, nodes.NestedSDFG):
                node.sdfg.parent_sdfg = parent.sdfg

    _, seq_branch, par_branch = version_block(
        block,
        loop.label + "_dispatch",
        (condition_expr, sequential_clone, loop.label + "_seq_branch"),
        (None, block, loop.label + "_par_branch"),
    )
    # A transient both arms name stays outside the lifted map, so every iteration writes the same one
    own_local_transients(block, [sequential_clone])

    # Lift the loop inside the False branch to a Map.

    root = parent.sdfg
    while root.parent_sdfg is not None:
        root = root.parent_sdfg
    if block is not loop:
        # The clone brought its own nested sdfgs along.
        root.reset_cfg_list()
    for container, fact in premises:
        if container not in par_branch.sdfg.arrays or any(
            other not in par_branch.sdfg.arrays for other in fact.containers()
        ):
            continue
        checked = dataclasses.replace(fact, source=symbolic.PremiseSource.CHECKED)
        par_branch.sdfg.premise_repo.add(container, checked, at=par_branch)
    # ScatterToGuardedMaps propagates once
    parallelize_loop(root, loop, proven=True, contract_arrays=targets, propagate=False)
    # The parallel arm is the else branch, so it runs under the negated guard.
    label_arms(par_branch, seq_branch, f"not ({condition_expr})", meaning=meaning)


__all__ = [
    "ScatterToGuardedMaps",
    "detect_scatter_idx_arrays",
    "detect_scatter_loops_and_idx_arrays",
    "indirect_write_needs_injectivity",
    "nested_write_is_accumulation",
]
