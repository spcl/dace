# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Fuse adjacent scopes over one shared dependence analysis.

Distribution splits a body so each part that can be parallel is a perfect nest; fusion is the
answer after parallelization: adjacent loops or maps over the same or a shared iteration space
whose dependences allow it are one, so no intermediate array is written and read. Both decisions
are answers of ONE dependence analysis: a pair fuses unless a dependence between the two scopes
points the exposed direction (a flow the consumer reads ahead of, an anti the producer reads
behind, an output to different cells). An unpinned (unknown-distance) dependence never refuses:
the surgery's own legality check decides those pairs exactly as it did before this pass existed.
The rewrites stay where they were: loop bodies merge in the loop-fusion code, maps in
``MapFusionVertical`` and ``MapFusionHorizontal`` (both main-owned).
"""

import collections
import warnings
from collections.abc import Callable, Iterator
from typing import Any

import sympy

from dace import SDFG, properties, subsets, symbolic
from dace.config import Config
from dace.ordered import OrderedSet
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.sdfg import forget_all_facts, memoize_facts
from dace.sdfg.state import ControlFlowBlock, ControlFlowRegion, LoopRegion, SDFGState
from dace.sdfg.validation import validate_state
from dace.transformation import dataflow as dftrans
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation as xf
from dace.transformation.dataflow import map_fusion_helper as mfhelper
from dace.transformation.dataflow.distribute_tasklet_into_map import DistributeTaskletIntoMap
from dace.transformation.dataflow.map_expansion import MapExpansion
from dace.transformation.dataflow.map_fusion_helper import index_pairs, same_range
from dace.transformation.dataflow.map_partial_reduce_fusion import (
    MapPartialReduceFusion,
    MapReduceFusionUnlessPartial,
)
from dace.transformation.interstate.loop_fusion import LoopFusion
from dace.transformation.passes import analysis as ap
from dace.transformation.passes.canonicalize.dependences import (
    Dependence,
    DepKind,
    Statement,
    dependences,
)
from dace.transformation.passes.canonicalize.guarded_fusion import adjacent_identical
from dace.transformation.passes.canonicalize.reorder_state_for_loop_fusion import ReorderStateForLoopFusion
from dace.transformation.passes.iteration_domain import align_maps_to_unit_step
from dace.transformation.passes.pattern_matching import PatternApplyOnceEverywhere

#: Rounds of (vertical -> horizontal) fusion. Two, not a fixpoint: the second round is what the
#: first enables, and a fixpoint pays a third round that only confirms convergence.
FUSE_ROUNDS = 2

#: One expression: the pattern nodes in declaration order, and the edges required between them.
PatternShape = tuple[list[xf.PatternNode], set[tuple[int, int]]]

#: Applied transformations, by transformation name -- the report `PatternMatchAndApply` returns.
AppliedMap = dict[str, list[Any]]


def pattern_shapes(xform: xf.PatternTransformation) -> list[PatternShape]:
    """The declared expressions of ``xform`` as (nodes, edges) index pairs."""
    shapes: list[PatternShape] = []
    for expr in xform.expressions():
        pnodes = list(expr.nodes())
        index = {pn: i for i, pn in enumerate(pnodes)}
        shapes.append((pnodes, {(index[e.src], index[e.dst]) for e in expr.edges()}))
    return shapes


def induced_matches(
    state: SDFGState, pnodes: list[xf.PatternNode], pedges: set[tuple[int, int]]
) -> Iterator[list[nodes.Node]]:
    """Yield the induced matches of one small pattern in ``state``.

    Replaces the VF2 subgraph isomorphism the pattern matcher ran for these patterns: pattern node
    0 ranges over ``state.nodes()``, every later node over the successors of the image of the
    pattern node that points at it, and a candidate is rejected unless the edges induced among the
    images are exactly the pattern's. Same candidate set as VF2, in a deterministic order -- VF2
    read its own candidates out of a plain `set`, so its order was the set table's, not the graph's.
    """
    npat = len(pnodes)
    all_nodes = state.nodes()
    # Deduplicated successors, built from `state.edges()` because that is the order the collapsed
    # digraph's adjacency carried -- `out_edges()` can order one node's successors differently.
    # The generator dies before the caller applies anything, so the state cannot change under it.
    adjacency: dict[nodes.Node, dict[nodes.Node, None]] = {}
    for edge in state.edges():
        adjacency.setdefault(edge.src, {})[edge.dst] = None
    no_successors: dict[nodes.Node, None] = {}

    def successors(node: nodes.Node) -> dict[nodes.Node, None]:
        return adjacency.get(node, no_successors)

    # The pattern node whose image supplies the candidates for each level, or None for a free level.
    parents = [next((i for i in range(j) if (i, j) in pedges), None) for j in range(npat)]
    # A free level's candidates filtered by type once, in `state.nodes()` order, instead of once per
    #  image of the levels above it -- the horizontal pair pattern paid O(maps * nodes) per sweep.
    free_candidates = [
        [n for n in all_nodes if isinstance(n, pnodes[j].node)] if parents[j] is None else [] for j in range(npat)
    ]

    def extend(j: int, images: list[nodes.Node]) -> Iterator[list[nodes.Node]]:
        if j == npat:
            yield list(images)
            return
        candidates = free_candidates[j] if parents[j] is None else successors(images[parents[j]])
        node_type = pnodes[j].node
        for cand in candidates:
            if not isinstance(cand, node_type) or any(cand is img for img in images):
                continue
            if all(
                (cand in successors(img)) == ((i, j) in pedges) and (img in successors(cand)) == ((j, i) in pedges)
                for i, img in enumerate(images)
            ):
                images.append(cand)
                yield from extend(j + 1, images)
                images.pop()

    yield from extend(0, [])


def iteration_space(map_node: nodes.Map) -> tuple[Any, frozenset]:
    """What two Maps need in common for `find_parameter_remapping()` to exist: their schedule and their ranges, a bound
    spelled ``int_floor(x, 2)`` keyed like ``floor(x/2)`` as `mfhelper.same_range()` compares them."""
    ranges = (
        tuple(symbolic.comparable(b) if isinstance(b, sympy.Basic) and not b.is_Atom else b for b in r)
        for r in map_node.range.ranges
    )
    return map_node.schedule, frozenset(collections.Counter(ranges).items())


def align_step_equivalent_candidates(state: SDFGState) -> int:
    """Align every same-scope map pair that shares data and differs only in step; returns the pairs aligned.

    A pair shares data when one map's output access node feeds the other map (vertical fusion) or both
    maps read one access node (horizontal fusion).
    """
    entries = [n for n in state.nodes() if isinstance(n, nodes.MapEntry)]
    if len(entries) < 2:
        return 0
    # Identical ranges need no alignment, and nearly every state has only those: refuse before any walk.
    first_ranges = entries[0].map.range.ranges
    if all(entry.map.range.ranges == first_ranges for entry in entries[1:]):
        return 0
    scopes = state.scope_dict()
    inputs = {
        entry: dict.fromkeys(e.src for e in state.in_edges(entry) if isinstance(e.src, nodes.AccessNode))
        for entry in entries
    }
    outputs = {
        entry: dict.fromkeys(
            e.dst for e in state.out_edges(state.exit_node(entry)) if isinstance(e.dst, nodes.AccessNode)
        )
        for entry in entries
    }
    aligned = 0
    for index, first in enumerate(entries):
        for second in entries[index + 1 :]:
            if first.map.range.ranges == second.map.range.ranges or scopes[first] is not scopes[second]:
                continue
            shares_data = (
                any(node in inputs[second] for node in outputs[first])
                or any(node in inputs[first] for node in outputs[second])
                or any(node in inputs[second] for node in inputs[first])
            )
            if shares_data and align_maps_to_unit_step(state, first, second):
                aligned += 1
    return aligned


def refuses_fusion(kind: DepKind, distance: tuple[sympy.Basic, ...] | None) -> bool:
    """Whether a dependence of ``kind`` with ``distance`` forbids fusing its two scopes.

    The fused scope runs the producer body then the consumer body per iteration, so a flow the
    consumer reads ahead of (positive ``(dst - src)`` distance) would read stale values, an anti
    the producer reads behind of (negative ``(src - dst)`` distance, reported negated) would read
    overwritten ones, and an output to different cells would reorder the last writer. An unknown
    distance never refuses: the surgery's own legality check decides those pairs exactly as
    before, so a shape the analysis cannot pin (views, ranges, invariants) fuses exactly as often.
    """
    if distance is None:
        return False
    for part in distance:
        value = symbolic.simplify(part)
        if value == 0:
            continue
        if kind == DepKind.FLOW:
            if value.is_positive:
                return True
        elif kind == DepKind.ANTI:
            if value.is_negative:
                return True
        else:
            return True
    return False


def fuses_cleanly(found: list[Dependence]) -> bool:
    """Whether every dependence between two adjacent scopes allows one fused scope (see :func:`refuses_fusion`)."""
    return not any(refuses_fusion(dep.kind, dep.distance) for dep in found)


class GateCache:
    """The shared dependence analyses of one sweep, keyed by body and axes, dropped at every fusion."""

    def __init__(self) -> None:
        self.known: dict[tuple[int, tuple[str, ...]], tuple[list[Statement], list[Dependence]]] = {}

    def query(
        self, body: SDFGState | ControlFlowRegion, axes: tuple[str, ...]
    ) -> tuple[list[Statement], list[Dependence]] | None:
        """The statements and dependences of ``body`` over ``axes``, or ``None`` when the analysis fails.

        A failed analysis defers to the surgery (which decides the pair exactly as before) rather
        than refusing the fusion.
        """
        key = (id(body), axes)
        if key not in self.known:
            try:
                self.known[key] = dependences(body, axes)
            except Exception:
                return None
        return self.known[key]

    def clear(self) -> None:
        """Drop every cached analysis: a fusion changed the graph they describe."""
        self.known.clear()


def loop_pair_clean(cache: GateCache, region: ControlFlowRegion, first: LoopRegion, second: LoopRegion) -> bool:
    """Whether the shared analysis blesses fusing two adjacent loops: no dependence between the two
    loop statements points the exposed direction (see :func:`fuses_cleanly`). Statements the region
    analysis does not know, and pairs it cannot pin, defer to the loop-fusion legality check."""
    variable = first.loop_variable or second.loop_variable
    if variable is None:
        return True
    queried = cache.query(region, (variable,))
    if queried is None:
        return True
    statements, deps = queried
    index_of = {id(statement.node): index for index, statement in enumerate(statements)}
    if id(first) not in index_of or id(second) not in index_of:
        return True
    pair = {index_of[id(first)], index_of[id(second)]}
    return fuses_cleanly([dep for dep in deps if {dep.src, dep.dst} == pair])


def scope_pair_clean(
    cache: GateCache,
    state: SDFGState,
    first: nodes.MapEntry,
    second: nodes.MapEntry,
    axes: tuple[str, ...],
) -> bool:
    """Whether the shared analysis blesses fusing two maps: no dependence between the two scope
    statements points the exposed direction (see :func:`fuses_cleanly`). Scopes the state analysis
    folds away (nested maps), and pairs it cannot pin, defer to the map-fusion legality check."""
    queried = cache.query(state, axes)
    if queried is None:
        return True
    statements, deps = queried
    index_of = {id(statement.node): index for index, statement in enumerate(statements)}
    if id(first) not in index_of or id(second) not in index_of:
        return True
    pair = {index_of[id(first)], index_of[id(second)]}
    return fuses_cleanly([dep for dep in deps if {dep.src, dep.dst} == pair])


def split_accumulator_match(
    cfg: ControlFlowRegion, first: LoopRegion, init_state: SDFGState
) -> dict[str, ControlFlowBlock] | None:
    """The pattern nodes of ``first -> init_state -> loop -> state``, or ``None`` where the chain is not that."""
    into_second = cfg.out_edges(init_state)
    if len(into_second) != 1 or not isinstance(into_second[0].dst, LoopRegion):
        return None
    out_edges = cfg.out_edges(into_second[0].dst)
    if len(out_edges) != 1 or not isinstance(out_edges[0].dst, SDFGState):
        return None
    return dict(first=first, init_state=init_state, second=into_second[0].dst, post_state=out_edges[0].dst)


def shared_axes(
    producer: nodes.Map, consumer: nodes.Map, pairs: dict[str, str] | None = None, replicate: bool = False
) -> list[str] | None:
    """The producer parameters, in the consumer's parameter order, that iterate the consumer's ranges; ``None`` unless
    every consumer parameter has one and the producer keeps at least one axis of its own. With ``replicate``, a
    consumer parameter without one names a new producer axis (itself) and at least one must."""
    if len(consumer.params) >= len(producer.params) and not replicate:
        return None
    ranges = dict(zip(producer.params, producer.range.ranges, strict=False))
    crange_of = dict(zip(consumer.params, consumer.range.ranges, strict=False))
    # Two producer axes over one range are told apart by the dimension of the intermediate both maps index
    chosen = {
        c: p for c, p in (pairs or {}).items() if c in crange_of and p in ranges and same_range(ranges[p], crange_of[c])
    }
    if len(set(chosen.values())) != len(chosen):
        chosen = {}
    for cparam, crange in crange_of.items():
        if cparam in chosen:
            continue
        taken = set(chosen.values())
        match = next((p for p, r in ranges.items() if p not in taken and same_range(r, crange)), None)
        if match is None and replicate and cparam not in ranges:
            match = cparam
        if match is None:
            return None
        chosen[cparam] = match
    if replicate and all(p in ranges for p in chosen.values()):
        return None
    return [chosen[c] for c in consumer.params]


def names_in_scope(state: SDFGState, entry: nodes.MapEntry) -> OrderedSet[str]:
    """The free symbols of the scope at ``entry`` and every map parameter in it."""
    body = state.scope_subgraph(entry)
    names = OrderedSet(str(name) for name in body.free_symbols)
    for node in body.nodes():
        if isinstance(node, nodes.MapEntry):
            names.update(node.map.params)
    return names


def reads_no_data(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Whether the map at ``entry`` takes no input edge and its body names no data outside it: recomputing it costs
    index arithmetic only."""
    if state.in_degree(entry) > 0:
        return False
    body = state.scope_subgraph(entry, include_entry=False, include_exit=False)
    return not any(isinstance(n, (nodes.AccessNode, nodes.NestedSDFG, nodes.LibraryNode)) for n in body.nodes())


def reorder_map_params(entry: nodes.MapEntry, params: list[str]) -> None:
    """Permute ``entry``'s map parameters (and their ranges) into ``params`` order."""
    order = [entry.map.params.index(p) for p in params]
    entry.map.range.ranges = [entry.map.range.ranges[i] for i in order]
    entry.map.range.tile_sizes = [entry.map.range.tile_sizes[i] for i in order]
    entry.map.params = list(params)


def reads_whole_outputs(state: SDFGState, producer: nodes.MapEntry, consumer: nodes.MapEntry) -> bool:
    """Whether each ``consumer`` iteration reads all that ``producer`` writes to each intermediate between them: a
    per-iteration recompute then costs no more than those reads."""
    facts = state.sdfg.facts()
    for ie in state.out_edges(state.exit_node(producer)):
        for oe in state.out_edges(ie.dst):
            if oe.dst is not consumer or oe.dst_conn is None:
                continue
            inner = state.out_edges_by_connector(consumer, "OUT_" + oe.dst_conn[3:])
            if not any(not e.data.is_empty() and e.data.subset.covers(ie.data.subset, facts) for e in inner):
                return False
    return True


def shared_axes_candidates(
    state: SDFGState, inner_axis: list | None = None
) -> list[tuple[nodes.MapEntry, nodes.AccessNode, nodes.MapEntry, list[str], bool]]:
    """``(producer entry, transient, consumer entry, shared axes, split consumer)`` tuples of ``state`` whose three
    nodes share one scope, the split consumers last: the shared axes are parameters of the map with more axes, the
    consumer when ``split consumer``. A pair inside an enclosing map (velocity's level map) fuses like a top-level one."""
    sdict = state.scope_dict()
    found = []
    for node in state.data_nodes():
        scope = sdict[node]
        for ie in state.in_edges(node):
            if not isinstance(ie.src, nodes.MapExit):
                continue
            producer = state.entry_node(ie.src)
            if sdict[producer] is not scope:
                continue
            for oe in state.out_edges(node):
                if not isinstance(oe.dst, nodes.MapEntry) or sdict[oe.dst] is not scope:
                    continue
                pairs = index_pairs(state, ie, oe)
                axes, split_axes = None, None
                if len(oe.dst.map.params) != len(producer.map.params):
                    axes = shared_axes(producer.map, oe.dst.map, {c: p for p, c in pairs.items()})
                    split_axes = shared_axes(oe.dst.map, producer.map, pairs)
                if axes is None and reads_no_data(state, producer) and reads_whole_outputs(state, producer, oe.dst):
                    # The consumer's missing axes join the producer: each consumer iteration recomputes its slice
                    axes = shared_axes(producer.map, oe.dst.map, {c: p for p, c in pairs.items()}, replicate=True)
                    if axes is not None and not names_in_scope(state, producer).isdisjoint(axes):
                        axes = None
                if axes is not None:
                    found.append((producer, node, oe.dst, axes, False))
                # The consumer keeps its loop order: the shared axes are its outermost ones
                elif split_axes is not None and set(split_axes) == set(oe.dst.map.params[: len(split_axes)]):
                    found.append((producer, node, oe.dst, split_axes, True))
                elif split_axes is not None and inner_axis is not None:
                    inner_axis.append((producer, node, oe.dst, split_axes))
    # A split consumer keeps its other axes in a sequential inner map no top-level fusion reaches: split producers first
    return sorted(found, key=lambda candidate: candidate[4])


def record_hint(entry: nodes.MapEntry, hint: str) -> None:
    """Append ``hint`` to ``entry``'s ``specialization_hint``, once."""
    existing = entry.specialization_hint or ""
    if hint not in existing:
        entry.specialization_hint = f"{existing}\n{hint}" if existing else hint


def note_inner_axis_pair(
    producer: nodes.MapEntry, node: nodes.AccessNode, consumer: nodes.MapEntry, axes: list[str]
) -> None:
    """Hint, on both maps, the fusion a loop-order change would allow: canon keeps the consumer's order (user ruling).
    Each note names the intermediates, which ``ReadableNames`` renames with the rest of the hint, and the loop on the
    other side by what it does with them: a map has no name of its own in the rendering, and the other map's
    parameters are renamed in its scope only. One note per map: a second intermediate of the pair joins the first."""
    order = ", ".join(axes + [p for p in consumer.map.params if p not in axes])
    own = ", ".join(producer.map.params)
    record_pair_note(
        consumer,
        f"fusion: shares ({', '.join(axes)}) with the earlier loop that writes ",
        f", at an inner axis; alt: reorder this loop to ({order}), fuse the two, and keep {{data}} per iteration",
        node.data,
    )
    record_pair_note(
        producer,
        f"fusion: shares ({own}) with the later loop that reads ",
        ", at an inner axis of it; alt: reorder that loop to put them outermost, fuse the two, and keep {data} per "
        "iteration",
        node.data,
    )


def record_pair_note(entry: nodes.MapEntry, lead: str, tail: str, data: str) -> None:
    """Record ``lead + names + tail`` on ``entry``, ``{data}`` in ``tail`` the names too; a note with the same
    ``lead`` already there gains ``data`` among its names."""
    lines = (entry.specialization_hint or "").splitlines()
    for number, line in enumerate(lines):
        if line.startswith(lead):
            names = line[len(lead) :].split(", at an inner axis")[0].split(" and ")
            if data not in names:
                joined = " and ".join([*names, data])
                lines[number] = lead + joined + tail.replace("{data}", joined)
            entry.specialization_hint = "\n".join(lines)
            return
    record_hint(entry, lead + data + tail.replace("{data}", data))


@properties.make_properties
@xf.explicit_cf_compatible
class FuseScopes(ppl.Pass):
    """Fuse adjacent scopes whose dependences allow it, over one shared dependence analysis.

    Adjacent loops over the same range fuse when no dependence between them points the exposed
    direction; adjacent ranges and split accumulators rejoin structurally. Adjacent maps over the
    same iteration space fuse vertically when the hand-off is same-iteration (horizontally when
    nothing flows between them); a producer over more axes than its consumer splits at the shared
    axes first. A between-loops state moves past the second loop, and a free tasklet blocking map
    fusion distributes into the consumer map, as enabler steps. The rewrites stay in the
    loop-fusion code and in ``MapFusionVertical``/``MapFusionHorizontal`` (main-owned): this pass
    only decides which adjacent pair to attempt.

    With neither map fusion enabled the pass is loops only (the ``FuseLoops`` call sites): no
    map row runs, and the tasklet-distribution enabler is skipped with them.
    """

    CATEGORY: str = "Canonicalization"

    adjacent_only = properties.Property(
        dtype=bool,
        default=False,
        desc="Fuse only one loop split over adjacent ranges (and split accumulators), never two same-range loops.",
    )
    strict_dataflow = properties.Property(
        dtype=bool,
        default=True,
        desc="If `True` then the transformation will ensure a more stricter data flow.",
    )
    relaxed_dataflow = properties.Property(
        dtype=bool,
        default=True,
        desc="If `True` both Maps may update one container in place, and an ordering edge may join them, "
        "whatever `strict_dataflow` says.",
    )
    allow_intermediates_with_symbolic_size = properties.Property(
        dtype=bool,
        default=True,
        desc="If `True` vertical fusion may leave an intermediate of symbolic size (a dynamic allocation inside the Map).",
    )
    partial_reduce_fusion = properties.Property(
        dtype=bool,
        default=False,
        desc="If `True`, a Map feeding a partial Reduce whose result a Map over the kept axes reads elementwise is "
        "fused first by `MapPartialReduceFusion`, so the result fuses on into that Map instead of staying an array.",
    )
    perform_vertical_map_fusion = properties.Property(
        dtype=bool,
        default=True,
        desc="If `True`, the default, then allow vertical Map fusion: `MapReduceFusion` for a Map "
        "feeding a Reduce, then `MapFusionVertical` for a Map feeding a Map.",
    )
    perform_horizontal_map_fusion = properties.Property(
        dtype=bool,
        default=True,
        desc="If `True`, the default, then also perform horizontal Map fusion, see `MapFusionHorizontal`.",
    )
    align_step_equivalent_maps = properties.Property(
        dtype=bool,
        default=True,
        desc="Treat maps whose ranges differ only in step (e.g. 0:2N:2 and 0:N:1) as fusable by rewriting both "
        "onto one unit-step range before fusing.",
    )
    validate = properties.Property(
        dtype=bool,
        default=True,
        desc="If True, validates the SDFG after all transformations have been applied, when at least one applied.",
    )
    validate_all = properties.Property(
        dtype=bool, default=False, desc="If True, validates the SDFG after each transformation applies."
    )

    def __init__(
        self,
        adjacent_only: bool | None = None,
        strict_dataflow: bool | None = None,
        relaxed_dataflow: bool | None = None,
        allow_intermediates_with_symbolic_size: bool | None = None,
        partial_reduce_fusion: bool | None = None,
        perform_vertical_map_fusion: bool | None = None,
        perform_horizontal_map_fusion: bool | None = None,
        align_step_equivalent_maps: bool | None = None,
        validate: bool | None = None,
        validate_all: bool | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if adjacent_only is not None:
            self.adjacent_only = adjacent_only
        if strict_dataflow is not None:
            self.strict_dataflow = strict_dataflow
        if relaxed_dataflow is not None:
            self.relaxed_dataflow = relaxed_dataflow
        if allow_intermediates_with_symbolic_size is not None:
            self.allow_intermediates_with_symbolic_size = allow_intermediates_with_symbolic_size
        if partial_reduce_fusion is not None:
            self.partial_reduce_fusion = partial_reduce_fusion
        if perform_vertical_map_fusion is not None:
            self.perform_vertical_map_fusion = perform_vertical_map_fusion
        if perform_horizontal_map_fusion is not None:
            self.perform_horizontal_map_fusion = perform_horizontal_map_fusion
        if align_step_equivalent_maps is not None:
            self.align_step_equivalent_maps = align_step_equivalent_maps
        if validate is not None:
            self.validate = validate
        if validate_all is not None:
            self.validate_all = validate_all

        # Both map rows off is the loops-only mode of the FuseLoops call sites.

    def modifies(self) -> ppl.Modifies:
        return (
            ppl.Modifies.CFG
            | ppl.Modifies.States
            | ppl.Modifies.Nodes
            | ppl.Modifies.Edges
            | ppl.Modifies.Scopes
            | ppl.Modifies.AccessNodes
            | ppl.Modifies.Memlets
        )

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified & (
            ppl.Modifies.CFG
            | ppl.Modifies.States
            | ppl.Modifies.Nodes
            | ppl.Modifies.Edges
            | ppl.Modifies.Scopes
            | ppl.Modifies.AccessNodes
            | ppl.Modifies.Memlets
        )

    def depends_on(self):
        return [ap.FindSingleUseData]

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: How many scopes fused (enabler rewrites included), or ``None`` when nothing did."""
        run_maps = self.perform_vertical_map_fusion or self.perform_horizontal_map_fusion
        if run_maps and ap.FindSingleUseData.__name__ not in pipeline_results:
            # Called outside a pipeline, which is a supported use; do not mutate the caller's dict.
            pipeline_results = dict(pipeline_results)
            pipeline_results[ap.FindSingleUseData.__name__] = ap.FindSingleUseData().apply_pass(sdfg, {})
        fused = 0
        cache = GateCache()
        if self.adjacent_only:
            # Before parallelism derivation the pipeline joins split loops only: a same-range fusion
            # there merges two scatters the guard planner versions one nest at a time.
            for sd in sdfg.all_sdfgs_recursive():
                for cfg in list(sd.all_control_flow_regions()):
                    if isinstance(cfg, ControlFlowRegion):
                        while self.fuse_one_loop(sd, cfg, cache, adjacent_only=True):
                            fused += 1
                            cache.clear()
            return fused or None
        # Enabler: a state between two loops moves past the second, so the loops become adjacent.
        reordered = ReorderStateForLoopFusion().apply_pass(sdfg, {})
        fused += reordered or 0
        # Loops next: two fused loops put their maps in one body.
        for sd in sdfg.all_sdfgs_recursive():
            changed = True
            while changed:
                changed = False
                for cfg in list(sd.all_control_flow_regions()):
                    if isinstance(cfg, ControlFlowRegion) and self.fuse_one_loop(sd, cfg, cache):
                        fused += 1
                        changed = True
                        cache.clear()
                        break
        if not run_maps:
            return fused or None
        # Enabler: a free tasklet blocking map fusion distributes into the consumer map.
        distributed = PatternApplyOnceEverywhere([DistributeTaskletIntoMap()]).apply_pass(sdfg, {})
        fused += sum(len(found) for found in distributed.values()) if distributed else 0
        cache.clear()
        fused += self.fuse_maps(sdfg, pipeline_results, cache)
        if self.perform_vertical_map_fusion:
            fused += self.fuse_shared_axes(sdfg, pipeline_results, cache)
        # Nothing fused means the SDFG is the one the caller passed in; validating THAT is the
        # caller's contract (canonicalize: its own validate / validate_all), not a check of this pass's work.
        if fused and self.validate and (not self.validate_all):
            sdfg.validate()
        return fused or None

    @staticmethod
    def fuse_one_loop(sdfg: SDFG, cfg: ControlFlowRegion, cache: GateCache, adjacent_only: bool = False) -> bool:
        """Find and fuse one legal consecutive loop pair (or loop, init state, loop, fold state) inside ``cfg``.

        Same-range pairs fuse only when the shared analysis blesses them; adjacent ranges rejoin
        structurally (identical bodies run the same iterations in the same order, so no dependence
        can break), as does a split accumulator (the fold's own matcher decides).
        """
        for first in cfg.nodes():
            if not isinstance(first, LoopRegion):
                continue
            out_edges = cfg.out_edges(first)
            if len(out_edges) != 1:
                continue
            second = out_edges[0].dst
            if isinstance(second, SDFGState):
                where = split_accumulator_match(cfg, first, second)
                if where is not None and LoopFusion.can_be_applied_to(sdfg, expr_index=1, **where):
                    LoopFusion.apply_to(sdfg, expr_index=1, verify=False, annotate=False, save=False, **where)
                    return True
                continue
            if not isinstance(second, LoopRegion) or second is first:
                continue
            if adjacent_only and not adjacent_identical(first, second):
                continue
            if (
                not adjacent_only
                and not adjacent_identical(first, second)
                and not loop_pair_clean(cache, cfg, first, second)
            ):
                continue
            if LoopFusion.can_be_applied_to(sdfg, first=first, second=second):
                LoopFusion.apply_to(sdfg, first=first, second=second, verify=False, annotate=False, save=False)
                return True
        return False

    def fuse_maps(self, sdfg: SDFG, pipeline_results: dict[str, Any], cache: GateCache) -> int:
        """Fuse every fusable same-space map pair, vertical then horizontal, each attempted only when the
        shared analysis blesses it (see :func:`scope_pair_clean`); the surgery stays in the
        main-owned fusion transformations."""
        fusion_transforms = []
        if self.perform_vertical_map_fusion:
            # First in the vertical phase: the Map feeding the Reduce is this pattern's first node,
            # so folding it into a neighbour leaves the reduction reading a materialized array that
            # nothing removes afterwards.
            fusion_transforms.append(
                MapReduceFusionUnlessPartial() if self.partial_reduce_fusion else dftrans.MapReduceFusion()
            )

            # The single-use data reaches `can_be_applied` through `pipeline_results`, installed
            #  on the match before every probe -- not threaded in at construction (issue#1911).
            fusion_transforms.append(
                dftrans.MapFusionVertical(
                    strict_dataflow=self.strict_dataflow,
                    relaxed_dataflow=self.relaxed_dataflow,
                    allow_intermediates_with_symbolic_size=self.allow_intermediates_with_symbolic_size,
                )
            )

            if self.partial_reduce_fusion:
                # Last: the Maps producing the reduced operand have fused into the Map feeding the Reduce by now.
                fusion_transforms.append(MapPartialReduceFusion())

        if self.perform_horizontal_map_fusion:
            # NOTE: If horizontal Map fusion is enable it is important that it runs after vertical
            #   Map fusion. The reason is that it has to check any possible Map pair. Thus, the
            #   number of Maps should be as small as possible.
            fusion_transforms.append(dftrans.MapFusionHorizontal())

        explicit_cf = sdfg.root_sdfg.using_explicit_control_flow
        units: list[
            tuple[
                xf.PatternTransformation,
                list[PatternShape],
                Callable[[SDFGState, list[nodes.Node]], bool] | None,
            ]
        ] = []
        for xform in fusion_transforms:
            if explicit_cf and not xform.__explicit_cf_compatible__:
                warnings.warn(
                    f"Map fusion is skipping {type(xform).__name__} due to incompatibility with "
                    "experimental control flow blocks."
                )
                continue
            # The shared analysis only speaks about maps; the reduce shapes defer to the surgery.
            gate: Callable[[SDFGState, list[nodes.Node]], bool] | None = None
            if isinstance(xform, dftrans.MapFusionVertical):
                gate = FuseScopes.vertical_gate(cache)
            elif isinstance(xform, dftrans.MapFusionHorizontal):
                gate = FuseScopes.horizontal_gate(cache)
            units.append((xform, pattern_shapes(xform), gate))

        fusions = []
        for unit in units:
            if isinstance(unit[0], (dftrans.MapFusionVertical, dftrans.MapFusionHorizontal)):
                fusions.append(unit[0])
        for xform in fusions:
            xform.changed_connectors_only = True

        def forget_probes() -> None:
            probe = mfhelper.FusionProbe()
            for xform in fusions:
                xform.probe = probe

        forget_probes()
        applied: AppliedMap = collections.defaultdict(list)
        # The probes between two fusions share the facts of each SDFG; ``drain_shape`` drops them at every fusion.
        with memoize_facts(sdfg):
            for round_number in range(FUSE_ROUNDS):
                for cfg in sdfg.all_control_flow_regions(recursive=True):
                    for state_id, state in enumerate(cfg.nodes()):
                        if not isinstance(state, SDFGState):
                            continue
                        if self.align_step_equivalent_maps and align_step_equivalent_candidates(state):
                            forget_all_facts(sdfg)
                            forget_probes()
                            cache.clear()
                        for xform, shapes, gate in units:
                            self.drain_shape(
                                xform,
                                shapes,
                                cfg,
                                state,
                                state_id,
                                pipeline_results,
                                applied,
                                forget_probes,
                                cache,
                                gate,
                            )
        for xform in fusions:
            xform.probe = None

        return sum(len(found) for found in applied.values())

    @staticmethod
    def vertical_gate(cache: GateCache) -> Callable[[SDFGState, list[nodes.Node]], bool]:
        """Bless the producer-exit, intermediate, consumer-entry triples the shared analysis allows to fuse."""

        def blessed(state: SDFGState, images: list[nodes.Node]) -> bool:
            producer = state.entry_node(images[0])
            consumer = images[-1]
            if not isinstance(consumer, nodes.MapEntry):
                return True
            return scope_pair_clean(cache, state, producer, consumer, tuple(producer.map.params))

        return blessed

    @staticmethod
    def horizontal_gate(cache: GateCache) -> Callable[[SDFGState, list[nodes.Node]], bool]:
        """Bless the same-space map pairs the shared analysis allows to fuse side by side."""

        def blessed(state: SDFGState, images: list[nodes.Node]) -> bool:
            first, second = images[0], images[1]
            if not isinstance(first, nodes.MapEntry) or not isinstance(second, nodes.MapEntry):
                return True
            return scope_pair_clean(cache, state, first, second, tuple(first.map.params))

        return blessed

    def drain_shape(
        self,
        xform: xf.PatternTransformation,
        shapes: list[PatternShape],
        cfg: ControlFlowRegion,
        state: SDFGState,
        state_id: int,
        pipeline_results: dict[str, Any],
        applied: AppliedMap,
        forget_probes: Callable[[], None],
        cache: GateCache,
        gate: Callable[[SDFGState, list[nodes.Node]], bool] | None,
    ) -> None:
        """Apply ``xform`` in ``state`` until nothing matches there any more; ``gate`` refuses the
        pairs the shared analysis forbids before the surgery is even probed.

        The fusions are single-state rewrites reading one fixed `FindSingleUseData` result, so a
        match in another state can neither appear nor vanish here -- draining state by state costs
        one state rescan per application instead of one whole-SDFG rescan.
        """
        name = type(xform).__name__
        owner = cfg.sdfg
        # The structural refusal of nearly every candidate, ahead of the match it would set up.
        spaces: dict[nodes.Map, tuple[Any, frozenset]] = {}
        is_fusion = isinstance(xform, (dftrans.MapFusionVertical, dftrans.MapFusionHorizontal))

        def same_space(first: nodes.Map, second: nodes.Map) -> bool:
            for map_node in (first, second):
                if map_node not in spaces:
                    spaces[map_node] = iteration_space(map_node)
            return spaces[first] == spaces[second]

        # What this sweep probed: a fusion goes on with the matches after it instead of probing every refusal again, and
        #  the next sweep, which a fusion always asks for, probes them all against the graph as it stands.
        probed: set[tuple[nodes.Node, ...]] = set()
        fused = False
        progress = True
        while progress:
            progress = False
            # `cfg_id` is a `cfg_list.index()` scan; nothing a probe does can move the region.
            cfg_id = cfg.cfg_id
            for expr_index, (pnodes, pedges) in enumerate(shapes):
                for images in induced_matches(state, pnodes, pedges):
                    if is_fusion and not same_space(images[0].map, images[-1].map):
                        continue
                    if tuple(images) in probed:
                        continue
                    if gate is not None and not gate(state, images):
                        continue
                    probed.add(tuple(images))
                    # Matched by node OBJECT: `PatternNode.__get__` returns a non-int as-is, so there is no
                    #  per-sweep node index, no `expressions()` rebuild and no O(index) node walk per read.
                    xform.setup_match(owner, cfg_id, state_id, dict(zip(pnodes, images)), expr_index, override=True)
                    # `setup_match` resets it, so the cached analysis is installed after the call.
                    xform._pipeline_results = pipeline_results
                    xform.permissive = False
                    try:
                        matched = xform.can_be_applied(state, expr_index, owner, permissive=False)
                    except Exception as exception:
                        if Config.get_bool("optimizer", "match_exception"):
                            raise
                        print(
                            f"WARNING: {name}::can_be_applied triggered a "
                            f"{type(exception).__name__} exception: {exception}"
                        )
                        continue
                    if not matched:
                        continue
                    with memoize_facts(state, active=False):
                        applied[name].append(xform.apply(state, owner))
                    forget_all_facts(state)
                    forget_probes()
                    cache.clear()
                    if self.validate_all:
                        validate_state(state, state_id, owner, initialized_transients=set(owner.arrays.keys()))
                    progress = fused = True
                    break
                if progress:
                    break
            if fused and not progress:
                probed.clear()
                progress, fused = True, False

    def fuse_shared_axes(self, sdfg: SDFG, pipeline_results: dict[str, Any], cache: GateCache) -> int:
        """Fuse each producer map with a consumer map over a subset of its axes, attempting only the
        pairs the shared analysis blesses (see :func:`scope_pair_clean`); the module docstring of
        the retired pass describes the shapes."""
        fusion = dftrans.MapFusionVertical(
            allow_intermediates_with_symbolic_size=self.allow_intermediates_with_symbolic_size,
            relaxed_dataflow=self.relaxed_dataflow,
        )
        fused = 0
        for sd in sdfg.all_sdfgs_recursive():
            for state in sd.states():
                # Keyed by transient and the map not split: a merge-back rebuilds the split map, never these two
                tried: set[tuple[nodes.AccessNode, nodes.MapEntry]] = set()
                # Filled by the last walk, the one over the graph as this state ends up
                inner_axis: list[tuple[nodes.MapEntry, nodes.AccessNode, nodes.MapEntry, list[str]]] = []
                progress = True
                while progress:
                    progress = False
                    inner_axis.clear()
                    for producer, node, consumer, axes, split_consumer in shared_axes_candidates(state, inner_axis):
                        kept = producer if split_consumer else consumer
                        if (node, kept) in tried:
                            continue
                        if not scope_pair_clean(cache, state, producer, consumer, tuple(axes)):
                            tried.add((node, kept))
                            progress = True
                            break
                        restored = self.try_shared_axes_fuse(
                            sd, state, producer, node, consumer, axes, split_consumer, fusion, pipeline_results
                        )
                        if restored is None:
                            fused += 1
                            cache.clear()
                        else:
                            tried.add((node, kept))
                        # Either way the split map's entry was rebuilt: the remaining candidates name the old one
                        progress = True
                        break
                for producer, node, consumer, axes in inner_axis:
                    note_inner_axis_pair(producer, node, consumer, axes)
        return fused

    @staticmethod
    def try_shared_axes_fuse(
        sdfg: SDFG,
        state: SDFGState,
        producer: nodes.MapEntry,
        node: nodes.AccessNode,
        consumer: nodes.MapEntry,
        axes: list[str],
        split_consumer: bool,
        fusion: dftrans.MapFusionVertical,
        pipeline_results: dict[str, Any],
    ) -> nodes.MapEntry | None:
        """Split the producer (the consumer when ``split_consumer``) at ``axes`` and fuse the outer map with the other
        map through ``node``: ``None`` when fused, else the entry of the split map merged back as it was."""
        split = consumer if split_consumer else producer
        # The split propagates the memlets on the map's boundary anew; a refused split puts these back
        boundary = {("in", e.src, e.src_conn, e.dst_conn): e.data for e in state.in_edges(split)}
        boundary.update(
            {("out", e.dst, e.src_conn, e.dst_conn): e.data for e in state.out_edges(state.exit_node(split))}
        )
        original = list(split.map.params)
        collapse = split.map.collapse
        # A replicated axis is new to the producer: it iterates the consumer's range and ``reorder_map_params`` drops it again
        added = [] if split_consumer else [(r, a) for r, a in zip(consumer.map.range.ranges, axes) if a not in original]
        for crange, axis in added:
            tiles = [*split.map.range.tile_sizes, 1]
            split.map.params = [*split.map.params, axis]
            split.map.range = subsets.Range([*split.map.range.ranges, crange])
            split.map.range.tile_sizes = tiles
        # A thread block sized for all of the split map's axes fits none of the maps it splits into
        block = split.map.gpu_block_size
        rest = [p for p in original if p not in axes]
        reorder_map_params(split, axes + rest)
        expansion = MapExpansion()
        expansion.setup_match(
            sdfg, state.parent_graph.cfg_id, state.block_id, {MapExpansion.map_entry: split}, 0, override=True
        )
        expansion.expansion_limit = len(axes)
        # The inner map keeps the split map's schedule: a Sequential one (the expansion's default) no longer fuses
        # with the Default ones beside it
        expansion.inner_schedule = None
        entries = expansion.apply(state, sdfg)
        outer, inner = entries[0], entries[-1]
        outer.map.gpu_block_size = None
        # Expansion leaves one map per shared axis; they become one outer map again.
        for middle in entries[1 : len(axes)]:
            outer, outer_exit = sdutil.merge_maps(state, outer, state.exit_node(outer), middle, state.exit_node(middle))
        first, second = (producer, outer) if split_consumer else (outer, consumer)
        fusion.setup_match(
            sdfg,
            state.parent_graph.cfg_id,
            state.block_id,
            {
                dftrans.MapFusionVertical.first_map_exit: state.exit_node(first),
                dftrans.MapFusionVertical.array: node,
                dftrans.MapFusionVertical.second_map_entry: second,
            },
            0,
            override=True,
        )
        fusion._pipeline_results = pipeline_results
        if fusion.can_be_applied(state, 0, sdfg):
            fusion.apply(state, sdfg)
            forget_all_facts(sdfg)
            return None
        # A consumer that only accumulates into the producer's output (``flag[i] = 0`` then ``flag[i] ||= ...``) reads
        # nothing of it: the two maps fuse side by side, the write ordered before the accumulation in each iteration
        if split_consumer:
            horizontal = dftrans.MapFusionHorizontal()
            horizontal.setup_match(
                sdfg,
                state.parent_graph.cfg_id,
                state.block_id,
                {
                    dftrans.MapFusionHorizontal.first_parallel_map_entry: first,
                    dftrans.MapFusionHorizontal.second_parallel_map_entry: second,
                },
                0,
                override=True,
            )
            if horizontal.can_be_applied(state, 0, sdfg):
                horizontal.apply(state, sdfg)
                forget_all_facts(sdfg)
                return None
        merged, merged_exit = sdutil.merge_maps(state, outer, state.exit_node(outer), inner, state.exit_node(inner))
        for edge in state.in_edges(merged):
            edge.data = boundary.get(("in", edge.src, edge.src_conn, edge.dst_conn), edge.data)
        for edge in state.out_edges(merged_exit):
            edge.data = boundary.get(("out", edge.dst, edge.src_conn, edge.dst_conn), edge.data)
        reorder_map_params(merged, original)
        merged.map.collapse = collapse
        merged.map.gpu_block_size = block
        return merged


__all__ = [
    "FuseScopes",
    "fuses_cleanly",
    "refuses_fusion",
]
