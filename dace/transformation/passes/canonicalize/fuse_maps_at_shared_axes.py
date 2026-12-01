# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Fuse a producer map and a consumer map where one iterates over a subset of the other's axes, or where the producer
reads no data and takes the consumer's missing axes (recomputed per consumer iteration, index arithmetic only). A
consumer over more axes than its producer, such as a nest collapsed to ``[i, j]`` before the reset of its row
accumulator fused in, splits at the shared axes and fuses with it, side by side when it only accumulates into the
producer's output."""

from typing import Any

from dace import SDFG, SDFGState, properties, subsets
from dace.ordered import OrderedSet
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.sdfg import forget_all_facts
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow.map_expansion import MapExpansion
from dace.transformation.dataflow.map_fusion_helper import index_pairs, same_range
from dace.transformation.dataflow.map_fusion_horizontal import MapFusionHorizontal
from dace.transformation.dataflow.map_fusion_vertical import MapFusionVertical
from dace.transformation.passes import analysis as ap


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


def reorder(entry: nodes.MapEntry, params: list[str]) -> None:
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


def candidates(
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
class FuseMapsAtSharedAxes(ppl.Pass):
    """Fuse each top-level producer map with a consumer map over a subset of its axes (module docstring); the
    vertical fusion is :class:`MapFusionVertical` with ``FuseMaps``' canonicalization settings."""

    CATEGORY: str = "Simplification"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Scopes | ppl.Modifies.AccessNodes | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.Scopes | ppl.Modifies.AccessNodes | ppl.Modifies.Memlets))

    def depends_on(self):
        return [ap.FindSingleUseData]

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: The number of producer maps fused, or ``None`` when none was."""
        if ap.FindSingleUseData.__name__ not in pipeline_results:
            pipeline_results = dict(pipeline_results)
            pipeline_results[ap.FindSingleUseData.__name__] = ap.FindSingleUseData().apply_pass(sdfg, {})
        fusion = MapFusionVertical(allow_intermediates_with_symbolic_size=True, relaxed_dataflow=True)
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
                    for producer, node, consumer, axes, split_consumer in candidates(state, inner_axis):
                        kept = producer if split_consumer else consumer
                        if (node, kept) in tried:
                            continue
                        restored = self.try_fuse(
                            sd, state, producer, node, consumer, axes, split_consumer, fusion, pipeline_results
                        )
                        if restored is None:
                            fused += 1
                        else:
                            tried.add((node, kept))
                        # Either way the split map's entry was rebuilt: the remaining candidates name the old one
                        progress = True
                        break
                for producer, node, consumer, axes in inner_axis:
                    note_inner_axis_pair(producer, node, consumer, axes)
        return fused or None

    @staticmethod
    def try_fuse(
        sdfg: SDFG,
        state: SDFGState,
        producer: nodes.MapEntry,
        node: nodes.AccessNode,
        consumer: nodes.MapEntry,
        axes: list[str],
        split_consumer: bool,
        fusion: MapFusionVertical,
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
        # A replicated axis is new to the producer: it iterates the consumer's range and ``reorder`` drops it again
        added = [] if split_consumer else [(r, a) for r, a in zip(consumer.map.range.ranges, axes) if a not in original]
        for crange, axis in added:
            tiles = [*split.map.range.tile_sizes, 1]
            split.map.params = [*split.map.params, axis]
            split.map.range = subsets.Range([*split.map.range.ranges, crange])
            split.map.range.tile_sizes = tiles
        # A thread block sized for all of the split map's axes fits none of the maps it splits into
        block = split.map.gpu_block_size
        rest = [p for p in original if p not in axes]
        reorder(split, axes + rest)
        expansion = MapExpansion()
        expansion.setup_match(
            sdfg, state.parent_graph.cfg_id, state.block_id, {MapExpansion.map_entry: split}, 0, override=True
        )
        expansion.expansion_limit = len(axes)
        # The inner map keeps the split map's schedule: a Sequential one (the expansion's default) no longer fuses
        # with the Default maps beside it
        expansion.inner_schedule = None
        entries = expansion.apply(state, sdfg)
        outer, inner = entries[0], entries[-1]
        outer.map.gpu_block_size = None
        # Expansion leaves one map per shared axis; they become one outer map again.
        for middle in entries[1 : len(axes)]:
            outer, _ = sdutil.merge_maps(state, outer, state.exit_node(outer), middle, state.exit_node(middle))
        first, second = (producer, outer) if split_consumer else (outer, consumer)
        fusion.setup_match(
            sdfg,
            state.parent_graph.cfg_id,
            state.block_id,
            {
                MapFusionVertical.first_map_exit: state.exit_node(first),
                MapFusionVertical.array: node,
                MapFusionVertical.second_map_entry: second,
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
            horizontal = MapFusionHorizontal()
            horizontal.setup_match(
                sdfg,
                state.parent_graph.cfg_id,
                state.block_id,
                {
                    MapFusionHorizontal.first_parallel_map_entry: first,
                    MapFusionHorizontal.second_parallel_map_entry: second,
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
        reorder(merged, original)
        merged.map.collapse = collapse
        merged.map.gpu_block_size = block
        return merged
