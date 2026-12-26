# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fuse adjacent scopes: sequential loops, same-space maps, and maps over shared axes."""

from typing import Any

from ordered_set import OrderedSet

from dace import SDFG, SDFGState, dtypes, properties, subsets
from dace.frontend.operations import detect_reduction_type
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.sdfg import forget_all_facts
from dace.sdfg.state import ControlFlowRegion, LoopRegion, SymbolResolver
from dace.transformation import dataflow as dftrans
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.dataflow.distribute_tasklet_into_map import DistributeTaskletIntoMap
from dace.transformation.dataflow.map_expansion import MapExpansion
from dace.transformation.dataflow.map_fusion_helper import index_pairs, intermediate_index_pairs, same_range
from dace.transformation.interstate.loop_fusion import LoopFusion
from dace.transformation.passes import analysis as ap
from dace.transformation.passes.analysis.owner_axes import injective_scatter_params
from dace.transformation.passes.canonicalize.guarded_fusion import adjacent_identical
from dace.transformation.passes.fuse_maps import FuseMaps
from dace.transformation.passes.pattern_matching import PatternApplyOnceEverywhere

FUSION_MODIFIES = (
    ppl.Modifies.CFG
    | ppl.Modifies.States
    | ppl.Modifies.Nodes
    | ppl.Modifies.Edges
    | ppl.Modifies.Scopes
    | ppl.Modifies.AccessNodes
    | ppl.Modifies.Memlets
)


def shared_axes(
    producer: nodes.Map, consumer: nodes.Map, pairs: dict[str, str] | None = None, replicate: bool = False
) -> list[str] | None:
    """Producer params, in consumer order, iterating the consumer's ranges; ``None`` unless every consumer
    param has one and the producer keeps an axis of its own (with ``replicate``, a missing one names a new axis)."""
    if len(consumer.params) >= len(producer.params) and not replicate:
        return None
    ranges = dict(zip(producer.params, producer.range.ranges, strict=False))
    cranges = dict(zip(consumer.params, consumer.range.ranges, strict=False))
    # Two producer axes over one range are told apart by the dimension both maps index.
    chosen = {
        c: p for c, p in (pairs or {}).items() if c in cranges and p in ranges and same_range(ranges[p], cranges[c])
    }
    if len({*chosen.values()}) != len(chosen):
        chosen = {}
    for cparam, crange in cranges.items():
        if cparam in chosen:
            continue
        match = next((p for p, r in ranges.items() if p not in chosen.values() and same_range(r, crange)), None)
        if match is None and replicate and cparam not in ranges:
            match = cparam
        if match is None:
            return None
        chosen[cparam] = match
    if replicate and all(p in ranges for p in chosen.values()):
        return None
    return [chosen[c] for c in consumer.params]


def reorder_map_params(entry: nodes.MapEntry, params: list[str]) -> None:
    """Permute ``entry``'s map parameters, ranges and tile sizes into ``params`` order."""
    order = [entry.map.params.index(p) for p in params]
    entry.map.range.ranges = [entry.map.range.ranges[i] for i in order]
    entry.map.range.tile_sizes = [entry.map.range.tile_sizes[i] for i in order]
    entry.map.params = list(params)


def names_in_scope(state: SDFGState, entry: nodes.MapEntry) -> OrderedSet[str]:
    """Free symbols of the scope at ``entry`` plus every map parameter in it."""
    body = state.scope_subgraph(entry)
    names = OrderedSet(str(name) for name in body.free_symbols)
    for node in body.nodes():
        if isinstance(node, nodes.MapEntry):
            names.update(node.map.params)
    return names


def reads_no_data(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Whether ``entry`` takes no input and its body names no data outside it."""
    if state.in_degree(entry) > 0:
        return False
    body = state.scope_subgraph(entry, include_entry=False, include_exit=False)
    return not any(isinstance(n, (nodes.AccessNode, nodes.NestedSDFG, nodes.LibraryNode)) for n in body.nodes())


def reads_whole_outputs(state: SDFGState, producer: nodes.MapEntry, consumer: nodes.MapEntry) -> bool:
    """Whether each consumer iteration reads all the producer writes to each intermediate between them."""
    facts = state.sdfg.facts()
    for ie in state.out_edges(state.exit_node(producer)):
        for oe in state.out_edges(ie.dst):
            if oe.dst is not consumer or oe.dst_conn is None:
                continue
            inner = state.out_edges_by_connector(consumer, "OUT_" + oe.dst_conn[3:])
            if not any(not e.data.is_empty() and e.data.subset.covers(ie.data.subset, facts) for e in inner):
                return False
    return True


def writes_only_for(state: SDFGState, producer: nodes.MapEntry, consumer: nodes.MapEntry) -> bool:
    """Whether nothing but ``consumer`` reads what ``producer`` writes. An output that outlives the fusion would be
    written anew, whole, by every iteration of the axes the consumer brings: by all threads at once."""
    fusion = dftrans.MapFusionVertical()
    fusion._pipeline_results = None  # no analysis is cached here: the check scans the SDFG
    return all(
        isinstance(e.dst, nodes.AccessNode)
        and all(read.dst is consumer for read in state.out_edges(e.dst))
        and not fusion.is_shared_data(e.dst, state, state.sdfg)
        for e in state.out_edges(state.exit_node(producer))
    )


def waits_with_data(state: SDFGState, node: nodes.AccessNode, consumer: nodes.MapEntry) -> bool:
    """Whether another access of ``node``'s data waits for ``consumer``: every path to it from ``node`` passes there."""

    def reached(start: nodes.Node, skip: nodes.Node | None) -> OrderedSet[nodes.Node]:
        seen: OrderedSet[nodes.Node] = OrderedSet()
        todo = [start]
        while todo:
            for edge in state.out_edges(todo.pop()):
                if edge.dst is not skip and edge.dst not in seen:
                    seen.add(edge.dst)
                    todo.append(edge.dst)
        return seen

    waiting = reached(consumer, None) - reached(node, consumer)
    return any(isinstance(later, nodes.AccessNode) and later.data == node.data for later in waiting)


def serializes_a_kernel_axis(
    state: SDFGState, producer: nodes.MapEntry, consumer: nodes.MapEntry, axes: list[str], split_consumer: bool
) -> bool:
    """Whether fusing over ``axes`` runs an axis of a device kernel serially in each thread. Only work that feeds
    nothing but the inner map can be recomputed by each of its threads, which gives the kernel its axes back."""
    split = consumer if split_consumer else producer
    if split.map.schedule not in dtypes.GPU_KERNEL_SCHEDULES or len(split.map.params) <= len(axes):
        return False
    return not (split_consumer and writes_only_for(state, producer, consumer))


def shared_axes_candidates(
    state: SDFGState, inner_axis: list | None = None
) -> list[tuple[nodes.MapEntry, nodes.AccessNode, nodes.MapEntry, list[str], bool]]:
    """``(producer, transient, consumer, shared axes, split consumer)`` for scope-sharing map pairs in ``state``."""
    sdict = state.scope_dict()
    found: list[tuple[nodes.MapEntry, nodes.AccessNode, nodes.MapEntry, list[str], bool]] = []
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
                    if split_axes is not None and moves_scatter_inside(state, oe.dst, split_axes):
                        split_axes = None
                if (
                    axes is None
                    and reads_no_data(state, producer)
                    and reads_whole_outputs(state, producer, oe.dst)
                    and writes_only_for(state, producer, oe.dst)
                ):
                    # The consumer's missing axes join the producer: each consumer iteration recomputes its slice.
                    axes = shared_axes(producer.map, oe.dst.map, {c: p for p, c in pairs.items()}, replicate=True)
                    if axes is not None and not names_in_scope(state, producer).isdisjoint(axes):
                        axes = None
                if axes is not None and serializes_a_kernel_axis(state, producer, oe.dst, axes, False):
                    axes = None
                if split_axes is not None and serializes_a_kernel_axis(state, producer, oe.dst, split_axes, True):
                    split_axes = None
                if axes is not None:
                    found.append((producer, node, oe.dst, axes, False))
                # The consumer keeps its loop order: the shared axes are its outermost ones.
                elif split_axes is not None and set(split_axes) == set(oe.dst.map.params[: len(split_axes)]):
                    found.append((producer, node, oe.dst, split_axes, True))
                # Partial fusion: axes the consumer only sums over move innermost, under the shared ones.
                elif split_axes is not None and only_summed_over(state, oe.dst, split_axes):
                    found.append((producer, node, oe.dst, split_axes, True))
                elif split_axes is not None and inner_axis is not None:
                    inner_axis.append((producer, node, oe.dst, split_axes))
    return sorted(found, key=lambda candidate: candidate[4])


def moves_scatter_inside(state: SDFGState, entry: nodes.MapEntry, shared: list[str]) -> bool:
    """Whether running the ``shared`` axes of ``entry`` outside puts the axis a scatter is distinct along
    (``rhoc[nl[ig]] += aux[na, ig]`` along ``ig``) under axes it only accumulates over."""
    for edge in state.in_edges(state.exit_node(entry)):
        if not edge.data.is_empty() and edge.data.wcr is not None and edge.data.dynamic:
            owners = injective_scatter_params(state, entry, edge)
            if owners and owners.isdisjoint(shared):
                return True
    return False


def only_summed_over(state: SDFGState, entry: nodes.MapEntry, shared: list[str]) -> bool:
    """Whether every axis of ``entry`` outside ``shared`` is one its exit sums over: no write it makes is indexed
    by such an axis, and every write is a sum WCR, so the axis can run innermost in any order."""
    rest = {p for p in entry.map.params if p not in shared}
    writes = [e for e in state.in_edges(state.exit_node(entry)) if not e.data.is_empty()]
    return (
        bool(rest)
        and bool(writes)
        and all(
            e.data.wcr is not None
            and detect_reduction_type(e.data.wcr) == dtypes.ReductionType.Sum
            and rest.isdisjoint(str(s) for s in e.data.subset.free_symbols)
            for e in writes
        )
    )


def note_inner_axis_pair(
    producer: nodes.MapEntry, node: nodes.AccessNode, consumer: nodes.MapEntry, axes: list[str]
) -> None:
    """Hint both maps with the fusion a loop-order change would allow, once per pair per map."""
    data = node.data

    def record(entry: nodes.MapEntry, lead: str, tail: str) -> None:
        lines = (entry.specialization_hint or "").splitlines()
        for number, line in enumerate(lines):
            if line.startswith(lead):
                names = line[len(lead) :].split(", at an inner axis")[0].split(" and ")
                if data not in names:
                    joined = " and ".join([*names, data])
                    lines[number] = lead + joined + tail.replace("{data}", joined)
                    entry.specialization_hint = "\n".join(lines)
                return
        hint = lead + data + tail.replace("{data}", data)
        entry.specialization_hint = f"{entry.specialization_hint}\n{hint}" if entry.specialization_hint else hint

    order = ", ".join(axes + [p for p in consumer.map.params if p not in axes])
    record(
        consumer,
        f"fusion: shares ({', '.join(axes)}) with the earlier loop that writes ",
        f", at an inner axis; alt: reorder this loop to ({order}), fuse the two, and keep {{data}} per iteration",
    )
    record(
        producer,
        f"fusion: shares ({', '.join(producer.map.params)}) with the later loop that reads ",
        ", at an inner axis of it; alt: reorder that loop to put them outermost, fuse the two, and keep {data} per iteration",
    )


@properties.make_properties
@transformation.explicit_cf_compatible
class FuseScopes(ppl.Pass):
    """Fuse adjacent loops and maps (loops, then ``FuseMaps`` for same-space maps, then shared axes);
    with ``perform_map_fusion=False`` it is the loops-only pre-parallelism pass."""

    CATEGORY: str = "Canonicalization"
    adjacent_only = properties.Property(dtype=bool, default=False, desc="Adjacent-range loops only; loops only.")
    perform_map_fusion = properties.Property(dtype=bool, default=True, desc="Fuse maps as well as loops.")
    partial_reduce_fusion = properties.Property(dtype=bool, default=False, desc="Forwarded to `FuseMaps`.")
    validate = properties.Property(dtype=bool, default=True, desc="Validate the SDFG after fusion.")
    validate_all = properties.Property(dtype=bool, default=False, desc="Validate after each `FuseMaps` step.")

    def __init__(
        self,
        adjacent_only: bool | None = None,
        perform_map_fusion: bool | None = None,
        partial_reduce_fusion: bool | None = None,
        validate: bool | None = None,
        validate_all: bool | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if adjacent_only is not None:
            self.adjacent_only = adjacent_only
        if perform_map_fusion is not None:
            self.perform_map_fusion = perform_map_fusion
        if partial_reduce_fusion is not None:
            self.partial_reduce_fusion = partial_reduce_fusion
        if validate is not None:
            self.validate = validate
        if validate_all is not None:
            self.validate_all = validate_all

    def modifies(self) -> ppl.Modifies:
        return FUSION_MODIFIES

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & FUSION_MODIFIES)

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return [ap.FindSingleUseData]

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Fuse loops, then (when enabled) same-space and shared-axes maps; ``None`` when nothing fused."""
        run_maps = self.perform_map_fusion and not self.adjacent_only
        if run_maps and ap.FindSingleUseData.__name__ not in pipeline_results:
            pipeline_results = dict(pipeline_results)
            pipeline_results[ap.FindSingleUseData.__name__] = ap.FindSingleUseData().apply_pass(sdfg, {})
        fused = self.fuse_loops(sdfg)
        if run_maps:
            # A free tasklet blocking map fusion distributes into the consumer map.
            distributed = PatternApplyOnceEverywhere([DistributeTaskletIntoMap()]).apply_pass(sdfg, {})
            fused += sum(len(found) for found in distributed.values()) if distributed else 0
            applied = FuseMaps(
                strict_dataflow=True,
                relaxed_dataflow=True,
                allow_intermediates_with_symbolic_size=True,
                partial_reduce_fusion=self.partial_reduce_fusion,
                validate=self.validate,
                validate_all=self.validate_all,
            ).apply_pass(sdfg, pipeline_results)
            fused += sum(len(found) for found in applied.values()) if applied is not None else 0
            fused += self.fuse_shared_axes(sdfg, pipeline_results)
        if fused and self.validate and not self.validate_all:
            sdfg.validate()
        return fused or None

    def fuse_loops(self, sdfg: SDFG) -> int:
        """Fuse every qualifying consecutive loop pair in ``sdfg`` and nested SDFGs, to a fixpoint."""
        fused = 0
        for sd in sdfg.all_sdfgs_recursive():
            changed = True
            while changed:
                changed = False
                symbols = SymbolResolver()  # until a fusion changes the SDFG
                for cfg in list(sd.all_control_flow_regions()):
                    if isinstance(cfg, ControlFlowRegion) and self.fuse_one_loop(sd, cfg, symbols):
                        fused += 1
                        changed = True
                        break
        return fused

    def fuse_one_loop(self, sdfg: SDFG, cfg: ControlFlowRegion, symbols: SymbolResolver) -> bool:
        """Fuse one legal consecutive loop pair (or split-accumulator chain) in ``cfg`` via ``LoopFusion``. ``symbols``
        holds the facts of the SDFG as it is."""
        for first in cfg.nodes():
            if not isinstance(first, LoopRegion):
                continue
            out_edges = cfg.out_edges(first)
            if len(out_edges) != 1:
                continue
            second = out_edges[0].dst
            if isinstance(second, SDFGState):
                into_second = cfg.out_edges(second)
                if len(into_second) == 1 and isinstance(into_second[0].dst, LoopRegion):
                    after_second = cfg.out_edges(into_second[0].dst)
                    if len(after_second) == 1 and isinstance(after_second[0].dst, SDFGState):
                        where = {
                            "first": first,
                            "init_state": second,
                            "second": into_second[0].dst,
                            "post_state": after_second[0].dst,
                        }
                        if LoopFusion.can_be_applied_to(sdfg, expr_index=1, **where):
                            LoopFusion.apply_to(sdfg, expr_index=1, verify=False, annotate=False, save=False, **where)
                            return True
                continue
            if not isinstance(second, LoopRegion) or second is first:
                continue
            if self.adjacent_only and not adjacent_identical(first, second, symbols):
                continue
            if LoopFusion.can_be_applied_to(sdfg, first=first, second=second):
                LoopFusion.apply_to(sdfg, first=first, second=second, verify=False, annotate=False, save=False)
                return True
        return False

    def fuse_shared_axes(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int:
        """Fuse each producer map with a consumer map over a subset of its axes, to a fixpoint per state."""
        fusion = dftrans.MapFusionVertical(allow_intermediates_with_symbolic_size=True, relaxed_dataflow=True)
        fused = 0
        for sd in sdfg.all_sdfgs_recursive():
            for state in sd.states():
                # Keyed by transient and the map not split: a merge-back rebuilds the split map, never these two.
                tried: set[tuple[nodes.AccessNode, nodes.MapEntry]] = set()
                inner_axis: list[tuple[nodes.MapEntry, nodes.AccessNode, nodes.MapEntry, list[str]]] = []
                # Which transient connects two maps decides the verdict only through the index pairs it names and
                # whether an access of its data waits: the other transients of a refused pair are not split for again.
                refused: set[tuple] = set()
                # A merge-back rebuilds the split map's entry: the pair is known by the entry it replaced.
                origin: dict[nodes.MapEntry, nodes.MapEntry] = {}
                progress = True
                while progress:
                    progress = False
                    inner_axis.clear()
                    for producer, node, consumer, axes, split_consumer in shared_axes_candidates(state, inner_axis):
                        kept = producer if split_consumer else consumer
                        if (node, kept) in tried:
                            continue
                        pairs = intermediate_index_pairs(state, state.exit_node(producer), node, consumer)
                        key = (
                            origin.get(producer, producer),
                            origin.get(consumer, consumer),
                            tuple(axes),
                            split_consumer,
                            tuple(sorted(pairs.items())),
                        )
                        if key in refused:
                            tried.add((node, kept))
                            continue
                        # Data an access waiting for the consumer needs stays whole: a split producer would save no
                        # storage and walk it across its layout
                        waits = waits_with_data(state, node, consumer)
                        rebuilt = self.try_shared_axes_fuse(
                            sd, state, producer, node, consumer, axes, split_consumer, waits, fusion, pipeline_results
                        )
                        if rebuilt is None:
                            fused += 1
                            refused.clear()
                        else:
                            tried.add((node, kept))
                            split = consumer if split_consumer else producer
                            origin[rebuilt] = origin.get(split, split)
                            if not waits:
                                refused.add(key)
                        # Either way the split map's entry was rebuilt: the remaining candidates name the old one.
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
        waits: bool,
        fusion: dftrans.MapFusionVertical,
        pipeline_results: dict[str, Any],
    ) -> nodes.MapEntry | None:
        """Split the producer (consumer if ``split_consumer``) at ``axes`` and fuse the outer map through ``node``,
        unless an access of its data ``waits`` for the consumer. ``None`` when fused, else the split map's new entry."""
        split = consumer if split_consumer else producer
        # The split propagates boundary memlets anew; a refused split puts these back.
        boundary = {("in", e.src, e.src_conn, e.dst_conn): e.data for e in state.in_edges(split)}
        boundary.update(
            {("out", e.dst, e.src_conn, e.dst_conn): e.data for e in state.out_edges(state.exit_node(split))}
        )
        original, collapse, block = list(split.map.params), split.map.collapse, split.map.gpu_block_size
        original_tiles = list(split.map.range.tile_sizes)
        # A replicated axis is new to the producer: it iterates the consumer's range.
        if not split_consumer:
            ranges, tiles = list(split.map.range.ranges), list(split.map.range.tile_sizes)
            replicated = False
            for crange, axis in zip(consumer.map.range.ranges, axes, strict=False):
                if axis not in original:
                    tiles = [*tiles, 1]
                    ranges = [*ranges, crange]
                    split.map.params = [*split.map.params, axis]
                    replicated = True
            if replicated:
                # ``Range.__init__`` resets tile_sizes to [1]*len(ranges); re-apply the saved ones (with 1 per new axis).
                split.map.range = subsets.Range(ranges)
                split.map.range.tile_sizes = tiles
        # A thread block sized for all of the split map's axes fits none of the maps it splits into.
        reorder_map_params(split, axes + [p for p in original if p not in axes])
        expansion = MapExpansion()
        expansion.setup_match(
            sdfg, state.parent_graph.cfg_id, state.block_id, {MapExpansion.map_entry: split}, 0, override=True
        )
        expansion.expansion_limit = len(axes)
        # The inner map keeps the split map's schedule: a Sequential one no longer fuses with the Default maps beside it.
        expansion.inner_schedule = None
        entries = expansion.apply(state, sdfg)
        outer, inner = entries[0], entries[-1]
        outer.map.gpu_block_size = None
        for middle in entries[1 : len(axes)]:
            outer, outer_exit = sdutil.merge_maps(state, outer, state.exit_node(outer), middle, state.exit_node(middle))
        first, second = (producer, outer) if split_consumer else (outer, consumer)
        match = {
            dftrans.MapFusionVertical.first_map_exit: state.exit_node(first),
            dftrans.MapFusionVertical.array: node,
            dftrans.MapFusionVertical.second_map_entry: second,
        }
        fusion.setup_match(sdfg, state.parent_graph.cfg_id, state.block_id, match, 0, override=True)
        fusion._pipeline_results = pipeline_results
        if not waits and fusion.can_be_applied(state, 0, sdfg):
            fusion.apply(state, sdfg)
            forget_all_facts(sdfg)
            return None
        # A consumer that only accumulates into the producer's output reads nothing of it: fuse side by side.
        if split_consumer:
            horizontal = dftrans.MapFusionHorizontal()
            hmatch = {
                dftrans.MapFusionHorizontal.first_parallel_map_entry: first,
                dftrans.MapFusionHorizontal.second_parallel_map_entry: second,
            }
            horizontal.setup_match(sdfg, state.parent_graph.cfg_id, state.block_id, hmatch, 0, override=True)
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
        merged.map.range.tile_sizes = original_tiles
        return merged
