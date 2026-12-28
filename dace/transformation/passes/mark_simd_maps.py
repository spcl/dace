# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Marks the maps whose innermost loop can carry an OpenMP ``simd`` clause."""

import copy
from dataclasses import dataclass
from typing import Any

from dace import SDFG, dtypes, properties, subsets, symbolic
from dace import graphlib as nx
from dace.frontend import operations
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.infer_types import map_scope_carries_dependency
from dace.sdfg.state import LoopRegion, SDFGState, SymbolResolver
from dace.symbolic_facts import SMALL_CONSTANT_EXTENT
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.dataflow import MapExpansion
from dace.transformation.passes.analysis.map_scope import map_body_nodes
from dace.transformation.passes.analysis.owner_axes import owned_by_iteration
from dace.transformation.passes.analysis.scatter_privatization import map_reads_accumulator
from dace.transformation.passes.analysis.scatter_reductions import data_dependent_index
from dace.transformation.passes.canonicalize import annotate_loop_kinds
from dace.transformation.passes.unroll_small_maps import constant_trips, outside_every_map

OMP_DIRECTIVE = "#pragma omp"


def is_straight_line_map(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Whether ``entry`` is a map over a small literal domain whose every write lands in a scope-local transient:
    code of the enclosing iteration, which the compiler unrolls, rather than a loop to vectorize on its own (gem's
    ``sum(d * d)`` over three coordinates inside the loop over atoms). Each SIMD lane then holds its own copy."""
    trips = constant_trips(entry)
    if trips is None or trips >= SMALL_CONSTANT_EXTENT:
        return False
    for edge in state.out_edges(state.exit_node(entry)):
        if edge.data.is_empty():
            continue
        # Through the exits of enclosing maps (an accumulation of the enclosing loop) to where the value lands
        dst = state.memlet_path(edge)[-1].dst
        if not isinstance(dst, nodes.AccessNode):
            return False
        desc = state.sdfg.arrays[dst.data]
        if not desc.transient or not desc.lifetime.is_automatic:
            return False
        # At the top level of a state the transient must live inside an enclosing map, not beside it
        if state.entry_node(dst) is None and state.sdfg.parent_nsdfg_node is None:
            return False
    return True


def few_lanes(state: SDFGState, map_entry: nodes.MapEntry, resolver: SymbolResolver) -> bool:
    """Whether the innermost dimension of ``map_entry`` runs a ``SMALL`` symbolic count (``0:order + 1``): fewer trips
    than a vector has lanes, unknown to the compiler, so a forced ``simd`` runs masked gathers where the compiler's
    own cost model unrolls (WarpX's shape-factor taps: 1.25x slower with the clause)."""
    trips = map_entry.map.range.size()[-1]
    if not symbolic.issymbolic(trips):
        return False
    # Only a count over SMALL names needs the facts at the map, which cost a scope walk
    if not {str(free) for free in symbolic.pystr_to_symbolic(trips).free_symbols} <= state.sdfg.facts().small:
        return False
    return symbolic.is_small_extent(trips, resolver.facts_at(state, map_entry))


def map_body_is_leaf(state: SDFGState, map_entry: nodes.MapEntry) -> bool:
    """True if the map's body holds no Map and no loop, at any depth, except straight-line maps
    (:func:`is_straight_line_map`).

    A NestedSDFG is opened rather than refused on sight: an outlined body is often just
    straight-line dataflow. Inside one a loop takes two forms, a ``LoopRegion`` and a back
    edge in a plain state machine; a ``ConditionalBlock`` lowers to an ``if`` the vectorizer
    masks, so it does not disqualify. Anything undecidable reads as not a leaf.
    """

    def loop_and_map_free(sdfg: SDFG, seen: set[int]) -> bool:
        if id(sdfg) in seen:  # self-referential: refuse rather than recurse
            return False
        seen.add(id(sdfg))
        for cfr in sdfg.all_control_flow_regions():
            if isinstance(cfr, LoopRegion) or not nx.is_directed_acyclic_graph(cfr.nx):
                return False
        for st in sdfg.states():
            for n in st.nodes():
                if not node_is_loop_free(st, n, seen):
                    return False
        return True

    def node_is_loop_free(st: SDFGState, n: nodes.Node, seen: set[int]) -> bool:
        if isinstance(n, nodes.MapEntry):
            return is_straight_line_map(st, n)
        # A library node still to be expanded is undecidable here: its expansion routinely
        # lowers to a Map, and an ``omp parallel for`` inside a simd region does not compile.
        if isinstance(n, nodes.LibraryNode):
            return False
        # Neither does a directive the tasklet brings itself -- the OpenMP Reduce expansion
        # writes ``#pragma omp parallel for`` straight into the tasklet body.
        if isinstance(n, nodes.Tasklet):
            return OMP_DIRECTIVE not in n.code.as_string
        if isinstance(n, nodes.NestedSDFG):
            return n.sdfg is not None and loop_and_map_free(n.sdfg, seen)
        return True

    try:
        state.exit_node(map_entry)
    except (KeyError, StopIteration):
        return False
    # Scope membership: a reachability walk comes back empty past a write-only node
    return all(node_is_loop_free(state, n, set()) for n in map_body_nodes(state, map_entry))


def body_wcr(state: SDFGState, map_entry: nodes.MapEntry):
    """Every WCR the map body executes: the map exit's own in-edges, plus each edge inside a
    NestedSDFG the body holds, at any depth.

    The exit edges alone are not the whole story. A frontend-outlined body carries its
    accumulate INSIDE the nested SDFG (``oc[bsym] += w`` with the nested-SDFG-to-exit edge
    plain), and that write is a read-modify-write the clause would still let lanes
    interleave. Undecidable reads as "there is a WCR": the callers use this to WITHHOLD the
    clause, so missing one is a miscompile while an extra one only costs vectorization.
    """
    try:
        map_exit = state.exit_node(map_entry)
    except (KeyError, StopIteration):
        return []
    wcrs = [e.data.wcr for e in state.in_edges(map_exit) if e.data is not None and e.data.wcr is not None]
    for n in map_body_nodes(state, map_entry):
        if not isinstance(n, nodes.NestedSDFG) or n.sdfg is None:
            continue
        for inner in n.sdfg.all_sdfgs_recursive():
            for ist in inner.states():
                wcrs += [e.data.wcr for e in ist.edges() if e.data is not None and e.data.wcr is not None]
    return wcrs


def map_has_minmax_wcr(state: SDFGState, map_entry: nodes.MapEntry) -> bool:
    """True if a WCR the map body executes reduces with ``min``/``max``, whose NaN-preserving
    compare/branch combine vectorizers do not reliably fold, or with a custom combine, which is no
    more foldable. A fold that propagates NaN has a declared reduction, which GCC vectorizes.
    """
    return any(
        operations.detect_reduction_type(wcr)
        in (dtypes.ReductionType.Min, dtypes.ReductionType.Max, dtypes.ReductionType.Custom)
        for wcr in body_wcr(state, map_entry)
    )


def map_has_wcr(state: SDFGState, map_entry: nodes.MapEntry) -> bool:
    """True if the map body executes any WCR.

    A Sequential map lowers WCR to a plain ``wcr_fixed::reduce``, a read-modify-write of the
    target in the loop body: an accumulation into a fixed location carries across iterations,
    and a scatter (``hist[bin(a[i])] += 1``) can alias across them. ``simd`` asserts neither
    happens, so a Sequential map that reduces gets no clause. CPU_Multicore goes through
    ``reduce_atomic`` instead, which composes with the clause.
    """
    return bool(body_wcr(state, map_entry))


#: Combines with an OpenMP ``reduction`` clause of the same infix operator.
SIMD_REDUCTIONS = (
    dtypes.ReductionType.Sum,
    dtypes.ReductionType.Product,
    dtypes.ReductionType.Bitwise_And,
    dtypes.ReductionType.Bitwise_Or,
    dtypes.ReductionType.Bitwise_Xor,
    dtypes.ReductionType.Logical_And,
    dtypes.ReductionType.Logical_Or,
    dtypes.ReductionType.Min_Or_NaN,
    dtypes.ReductionType.Max_Or_NaN,
)


def lanes_fold_apart(state: SDFGState, edge: MultiConnectorEdge, param: str) -> bool:
    """Whether the fold at a map's exit ``edge`` updates one element, another one in every iteration of ``param``."""
    subset = edge.data.get_dst_subset(edge, state)
    return isinstance(subset, subsets.Range) and owned_by_iteration(subset, [param])


def folds_take_simd(state: SDFGState, map_entry: nodes.MapEntry) -> bool:
    """Whether every WCR the body of a Sequential map executes is one at the map's exit that ``simd`` allows: into
    another element per lane (:func:`lanes_fold_apart`), or a tasklet's accumulation into
    one element its innermost loop does not move: the code generator holds such an element in a register for the
    loop, and the loop then takes ``simd reduction``. The register is its decision; an accumulation it leaves in
    memory withholds the clause there."""
    map_exit = state.exit_node(map_entry)
    exit_wcrs = [e for e in state.in_edges(map_exit) if not e.data.is_empty() and e.data.wcr is not None]
    if len(exit_wcrs) != len(body_wcr(state, map_entry)):  # an accumulation inside a nested SDFG
        return False
    innermost = map_entry.map.params[-1]
    written: dict[str, set[str]] = {}
    for edge in state.in_edges(map_exit):
        if not edge.data.is_empty():
            name = state.memlet_path(edge)[-1].dst.data
            written.setdefault(name, set()).add(str(edge.data.get_dst_subset(edge, state)))
    for edge in exit_wcrs:
        if lanes_fold_apart(state, edge, innermost):
            # An access of another element could reach another lane's (``y[i] += ...; y[i + 1] += ...``)
            name = state.memlet_path(edge)[-1].dst.data
            if len(written[name]) == 1 and not map_reads_accumulator(state, map_entry, name):
                continue
            return False
        redtype = operations.detect_reduction_type(edge.data.wcr)
        dtype = state.sdfg.arrays[edge.data.data].dtype
        # An integer minimum or maximum is exact in any order; a floating-point one orders NaN by its operands
        exact_minmax = redtype in (dtypes.ReductionType.Min, dtypes.ReductionType.Max) and dtype in dtypes.INT_TYPES
        if (
            dtype not in dtypes.INT_TYPES | {dtypes.bool_, dtypes.float32, dtypes.float64}  # the clause's own types
            or edge.data.subset.num_elements() != 1
            or innermost in {str(s) for s in edge.data.subset.free_symbols}
            or not (redtype in SIMD_REDUCTIONS or exact_minmax)
            or not isinstance(state.memlet_path(edge)[0].src, nodes.Tasklet)
        ):
            return False
    return True


@dataclass(unsafe_hash=True)
@properties.make_properties
@transformation.explicit_cf_compatible
class MarkSIMDMaps(ppl.Pass):
    """
    Sets ``Map.omp_simd`` on the CPU maps whose innermost loop can carry an OpenMP ``simd`` clause.
    Code generation only renders the clause; the safety analysis lives here.
    """

    CATEGORY: str = "Optimization Preparation"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified & (ppl.Modifies.States | ppl.Modifies.Nodes | ppl.Modifies.Memlets)

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> set[tuple[int, str]] | None:
        """
        Marks every qualifying map in ``sdfg`` and its nested SDFGs.

        :param sdfg: The SDFG to modify.
        :param _: Pipeline results, unused.
        :return: The marked maps as ``(state id, map label)``, or ``None`` if none qualified.
        """
        marked: set[tuple[int, str]] = set()
        # One resolver for every expansion: each changes only the map it expands, so the SDFG's facts stay valid
        symbols = SymbolResolver()
        for nsdfg in sdfg.all_sdfgs_recursive():
            for state in nsdfg.states():
                candidates = [
                    n for n in state.nodes() if isinstance(n, nodes.MapEntry) and self.map_takes_simd(state, n, symbols)
                ]
                for entry in candidates:
                    # The clause vectorizes the loop it precedes, so a multidimensional map has to
                    # give its innermost dimension a map of its own first. MapExpansion returns the
                    # new nest outermost-first, and propagates the scope it rewrote by itself, so
                    # ``annotate`` stays off: a whole-SDFG propagation per map is quadratic.
                    if len(entry.map.params) > 1:
                        original = entry.specialization_hint
                        expansion = MapExpansion()
                        expansion.setup_match(
                            nsdfg,
                            state.parent_graph.cfg_id,
                            state.block_id,
                            {MapExpansion.map_entry: state.node_id(entry)},
                            0,
                        )
                        expansion.expansion_limit = len(entry.map.params) - 1
                        expansion.inner_schedule = dtypes.ScheduleType.Sequential
                        expansion.symbols = symbols
                        nest = expansion.apply(state, nsdfg)
                        # After the loop kinds were written: each loop of the nest says what it is on its own.
                        relabel_expanded(state, nest, original)
                        entry = nest[-1]
                    entry.map.omp_simd = True
                    marked.add((nsdfg.cfg_id, entry.map.label))
        return marked or None

    def map_takes_simd(self, state: SDFGState, map_entry: nodes.MapEntry, resolver: SymbolResolver) -> bool:
        """Whether this map's innermost loop can carry the clause."""
        if map_entry.map.unroll:  # its own pragma, and an unrolled body is not a loop to vectorize
            return False
        if few_lanes(state, map_entry, resolver):
            return False
        if is_straight_line_map(state, map_entry) and not (
            state.entry_node(map_entry) is None and outside_every_map(state.sdfg)
        ):
            return False  # code of the enclosing iteration, which vectorizes instead; simd does not nest
        if map_entry.map.collapse > 1:
            # HONOURED, not overridden. ``collapse(k)`` fuses k dimensions into one iteration space,
            # which is a request for their COMBINED trip count as thread parallelism, and it is the
            # opposite of what the clause needs -- fusing the loops leaves no inner loop to
            # vectorize. Taking the nest apart to vectorize would silently answer a different
            # question than the one asked, and it costs real parallelism when the outer dimension is
            # short: a ``[0:2, 0:1000000]`` nest goes from 2,000,000-way to 2-way. So an explicit
            # hint wins and this map keeps its collapsed, unvectorized form. Nothing in DaCe sets
            # the property (``Map.collapse`` defaults to 1), so this is the hand-written case only.
            return False
        if map_scope_carries_dependency(state, map_entry):
            # The clause asserts the iterations are independent. A loop-carried dependency the body
            # spells out WITHOUT a WCR -- an accumulator read and written at the same index every
            # iteration -- makes that assertion false just as a WCR does.
            return False
        if map_entry.map.schedule == dtypes.ScheduleType.CPU_Multicore:
            # A conflicted WCR write lowers through ``wcr_fixed::reduce_atomic``, which composes
            # with ``simd``, so only the min/max combine withholds the clause here.
            return (
                map_body_is_leaf(state, map_entry)
                and not map_has_minmax_wcr(state, map_entry)
                and not scatters_without_atomics(state, map_entry)
            )
        if map_entry.map.schedule == dtypes.ScheduleType.Sequential:
            return map_body_is_leaf(state, map_entry) and (
                not map_has_wcr(state, map_entry) or folds_take_simd(state, map_entry)
            )
        return False


def scatters_without_atomics(state: SDFGState, map_entry: nodes.MapEntry) -> bool:
    """Whether the map folds into data-dependent elements with non-atomic updates (a copy private to its thread), at
    any depth of nested SDFGs: two lanes of one vector may update one element."""
    # A memlet that writes a number of elements known at run time only, without an atomic (a plain tile scatter)
    if any(e.data.wcr_nonatomic and e.data.dynamic for e in state.scope_subgraph(map_entry).edges()):
        return True

    def body_collides(nsdfg: nodes.NestedSDFG, outer: list[nodes.NestedSDFG]) -> bool:
        for inner_state in nsdfg.sdfg.states():
            for edge in inner_state.edges():
                memlet = edge.data
                if not memlet.wcr_nonatomic:
                    continue
                if memlet.dynamic:
                    return True
                if memlet.wcr is not None and memlet.subset is not None and memlet.subset.num_elements() == 1:
                    if index_from_data([*outer, nsdfg], memlet.subset):
                        return True
            for node in inner_state.nodes():
                if isinstance(node, nodes.NestedSDFG) and body_collides(node, [*outer, nsdfg]):
                    return True
        return False

    return any(
        isinstance(node, nodes.NestedSDFG) and body_collides(node, []) for node in map_body_nodes(state, map_entry)
    )


def index_from_data(bodies: list[nodes.NestedSDFG], subset: subsets.Subset) -> bool:
    """Whether ``subset``, written in the innermost of the nested SDFGs ``bodies`` (outermost first), names an element
    one of them reads from data (:func:`data_dependent_index`)."""
    for body in reversed(bodies):
        if data_dependent_index(body.sdfg, subset, set(body.in_connectors)):
            return True
        subset = copy.deepcopy(subset)
        mapping = body.symbol_mapping
        subset.replace(
            {s: symbolic.pystr_to_symbolic(mapping[str(s)]) for s in subset.free_symbols if str(s) in mapping}
        )
    return False


def relabel_expanded(state: SDFGState, nest: list[nodes.MapEntry], original: str | None) -> None:
    """Give each map of an expanded nest its own class line; the outermost keeps the original's other lines."""
    for level, entry in enumerate(nest):
        head = annotate_loop_kinds.expanded_map_hint(state, entry, original)
        if head is None:
            continue
        notes = (original or "").split("\n")[1:] if level == 0 else []
        entry.specialization_hint = "\n".join([head, *notes])
