# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import collections
import warnings
from collections.abc import Callable, Iterator
from typing import Any

import sympy

from dace import SDFG, SDFGState, properties, symbolic, transformation
from dace.config import Config
from dace.ordered import OrderedSet
from dace.sdfg import nodes
from dace.sdfg.sdfg import forget_all_facts, memoize_facts
from dace.sdfg.state import ControlFlowRegion
from dace.sdfg.validation import validate_state
from dace.transformation import dataflow as dftrans
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation as xf
from dace.transformation.dataflow import map_fusion_helper as mfhelper
from dace.transformation.dataflow.map_partial_reduce_fusion import MapPartialReduceFusion, MapReduceFusionUnlessPartial
from dace.transformation.passes import analysis as ap
from dace.transformation.passes.iteration_domain import align_maps_to_unit_step

#: Rounds of (vertical -> horizontal) fusion. Two, not a fixpoint: the second round is what the
#: first enables, and a fixpoint pays a third round that only confirms convergence.
FUSE_ROUNDS = 2

#: One expression: the pattern nodes in declaration order, and the edges required between them.
PatternShape = tuple[list[xf.PatternNode], set[tuple[int, int]]]

#: Applied transformations, by transformation name -- the report `PatternMatchAndApply` returns.
AppliedMap = dict[str, list[Any]]


def _pattern_shapes(xform: xf.PatternTransformation) -> list[PatternShape]:
    """The declared expressions of ``xform`` as (nodes, edges) index pairs."""
    shapes: list[PatternShape] = []
    for expr in xform.expressions():
        pnodes = list(expr.nodes())
        index = {pn: i for i, pn in enumerate(pnodes)}
        shapes.append((pnodes, {(index[e.src], index[e.dst]) for e in expr.edges()}))
    return shapes


def _induced_matches(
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
    adjacency: dict[nodes.Node, OrderedSet[nodes.Node]] = {}
    for edge in state.edges():
        adjacency.setdefault(edge.src, OrderedSet()).add(edge.dst)
    no_successors: OrderedSet[nodes.Node] = OrderedSet()

    def successors(node: nodes.Node) -> OrderedSet[nodes.Node]:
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
        entry: OrderedSet(e.src for e in state.in_edges(entry) if isinstance(e.src, nodes.AccessNode))
        for entry in entries
    }
    outputs = {
        entry: OrderedSet(e.dst for e in state.out_edges(state.exit_node(entry)) if isinstance(e.dst, nodes.AccessNode))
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


@properties.make_properties
@transformation.explicit_cf_compatible
class FuseMaps(ppl.Pass):
    """Pass that combines `MapFusionVertical`, `MapFusionHorizonatl` and `FindSingleUseData` into one.

    Essentially, this function runs `FindSingleUseData` before `MapFusion`, this
    will speedup vertical fusion, as the SDFG has to be scanned only once.
    The pass accepts the combined options of `MapFusionVertical` and `MapFusionHorizontal`.
    In addition it also accepts `perform_vertical_map_fusion` and `perform_horizontal_map_fusion`
    flags, both default to `True`. They allow to enable disable the two fusion components.
    """

    CATEGORY: str = "Simplification"

    # Settings
    only_toplevel_maps = properties.Property(
        dtype=bool,
        default=False,
        desc="Only perform fusing if the Maps are in the top level.",
    )
    only_inner_maps = properties.Property(
        dtype=bool,
        default=False,
        desc="Only perform fusing if the Maps are inner Maps, i.e., does not have top level scope.",
    )

    strict_dataflow = properties.Property(
        dtype=bool,
        default=True,
        desc="If `True` then the transformation will ensure a more stricter data flow.",
    )

    relaxed_dataflow = properties.Property(
        dtype=bool,
        default=False,
        desc="If `True` both Maps may update one container in place, and an ordering edge may join them, "
        "whatever `strict_dataflow` says.",
    )
    assume_always_shared = properties.Property(
        dtype=bool,
        default=False,
        desc="If `True` then all intermediates will be classified as shared.",
    )
    require_exclusive_intermediates = properties.Property(
        dtype=bool,
        default=False,
        desc="If `True` then all intermediates need to be 'exclusive', i.e., they will be removed by the fusion.",
    )
    require_all_intermediates = properties.Property(
        dtype=bool,
        default=False,
        desc="If `True` all outputs of the first Map must be intermediate, i.e., going into the second Map.",
    )
    allow_intermediates_with_symbolic_size = properties.Property(
        dtype=bool,
        default=False,
        desc="If `True` vertical fusion may leave an intermediate of symbolic size (a dynamic allocation inside the Map).",
    )

    perform_vertical_map_fusion = properties.Property(
        dtype=bool,
        default=True,
        desc="If `True`, the default, then allow vertical Map fusion: `MapReduceFusion` for a Map "
        "feeding a Reduce, then `MapFusionVertical` for a Map feeding a Map.",
    )
    partial_reduce_fusion = properties.Property(
        dtype=bool,
        default=False,
        desc="If `True`, a Map feeding a partial Reduce whose result a Map over the kept axes reads elementwise is "
        "fused first by `MapPartialReduceFusion`, so the result fuses on into that Map instead of staying an array.",
    )
    perform_horizontal_map_fusion = properties.Property(
        dtype=bool,
        default=True,
        desc="If `True`, the default, then also perform horizontal Map fusion, see `MapFusionHorizontal`.",
    )

    only_if_common_ancestor = properties.Property(
        dtype=bool,
        default=False,
        desc="If `True` restrict parallel map fusion to maps that have a direct common ancestor.",
    )

    never_consolidate_edges = properties.Property(
        dtype=bool,
        default=False,
        desc="If `True`, always create a new connector, instead of reusing one that referring to the same data.",
    )
    consolidate_edges_only_if_not_extending = properties.Property(
        dtype=bool,
        default=False,
        desc="Only consolidate if this does not lead to an extension of the subset.",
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
        perform_vertical_map_fusion: bool | None = None,
        perform_horizontal_map_fusion: bool | None = None,
        only_inner_maps: bool | None = None,
        only_toplevel_maps: bool | None = None,
        strict_dataflow: bool | None = None,
        relaxed_dataflow: bool | None = None,
        assume_always_shared: bool | None = None,
        require_exclusive_intermediates: bool | None = None,
        require_all_intermediates: bool | None = None,
        allow_intermediates_with_symbolic_size: bool | None = None,
        only_if_common_ancestor: bool | None = None,
        consolidate_edges_only_if_not_extending: bool | None = None,
        never_consolidate_edges: bool | None = None,
        validate: bool | None = None,
        validate_all: bool | None = None,
        partial_reduce_fusion: bool | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if partial_reduce_fusion is not None:
            self.partial_reduce_fusion = partial_reduce_fusion
        if only_toplevel_maps is not None:
            self.only_toplevel_maps = only_toplevel_maps
        if only_inner_maps is not None:
            self.only_inner_maps = only_inner_maps
        if strict_dataflow is not None:
            self.strict_dataflow = strict_dataflow
        if relaxed_dataflow is not None:
            self.relaxed_dataflow = relaxed_dataflow
        if assume_always_shared is not None:
            self.assume_always_shared = assume_always_shared
        if require_exclusive_intermediates is not None:
            self.require_exclusive_intermediates = require_exclusive_intermediates
        if require_all_intermediates is not None:
            self.require_all_intermediates = require_all_intermediates
        if allow_intermediates_with_symbolic_size is not None:
            self.allow_intermediates_with_symbolic_size = allow_intermediates_with_symbolic_size
        if perform_vertical_map_fusion is not None:
            self.perform_vertical_map_fusion = perform_vertical_map_fusion
        if perform_horizontal_map_fusion is not None:
            self.perform_horizontal_map_fusion = perform_horizontal_map_fusion
        if only_if_common_ancestor is not None:
            self.only_if_common_ancestor = only_if_common_ancestor
        if validate is not None:
            self.validate = validate
        if validate_all is not None:
            self.validate_all = validate_all
        if never_consolidate_edges is not None:
            self.never_consolidate_edges = never_consolidate_edges
        if consolidate_edges_only_if_not_extending is not None:
            self.consolidate_edges_only_if_not_extending = consolidate_edges_only_if_not_extending

        if not (self.perform_vertical_map_fusion or self.perform_horizontal_map_fusion):
            raise ValueError("Neither perform `MapFusionVertical` nor `MapFusionHorizontal`")
        if not self.perform_vertical_map_fusion:
            unique_vertical_arguments = {
                "strict_dataflow": strict_dataflow,
                "assume_always_shared": assume_always_shared,
                "require_exclusive_intermediates": require_exclusive_intermediates,
                "require_all_intermediates": require_all_intermediates,
                "allow_intermediates_with_symbolic_size": allow_intermediates_with_symbolic_size,
            }
            specified_vertical_arguments = [arg for arg, val in unique_vertical_arguments.items() if val is not None]
            if specified_vertical_arguments:
                raise ValueError(
                    f"Used `FuseMaps` without vertical Map fusion, but speciefied: {', '.join(specified_vertical_arguments)}"
                )
        if not self.perform_horizontal_map_fusion:
            if only_if_common_ancestor is not None:
                raise ValueError(
                    "Used `FuseMaps` without horizontal Map fusion, but speciefied: only_if_common_ancestor"
                )

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Scopes | ppl.Modifies.AccessNodes | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified & (ppl.Modifies.Scopes | ppl.Modifies.AccessNodes | ppl.Modifies.Memlets | ppl.Modifies.States)

    def depends_on(self):
        return [ap.FindSingleUseData]

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """
        Fuses all Maps that can be fused in the SDFG, including its nested SDFGs.

        Candidates are enumerated directly -- a producer MapExit whose access node feeds a
        consumer MapEntry for the vertical phase, same-scope Map pairs for the horizontal one --
        instead of paying VF2 subgraph isomorphism to rediscover a structure that is already known.

        :param sdfg: The SDFG to modify.
        :param pipeline_results: The result of previous pipeline steps. If the result of
            `FindSingleUseData`, which `depends_on()` declares, is missing then the pass was
            called standalone and runs the analysis itself.
        :return: The numbers of Maps that were fused or `None` if none were fused.
        """
        if ap.FindSingleUseData.__name__ not in pipeline_results:
            # Called outside a pipeline, which is a supported use; do not mutate the caller's dict.
            pipeline_results = dict(pipeline_results)
            pipeline_results[ap.FindSingleUseData.__name__] = ap.FindSingleUseData().apply_pass(sdfg, {})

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
                    only_inner_maps=self.only_inner_maps,
                    only_toplevel_maps=self.only_toplevel_maps,
                    strict_dataflow=self.strict_dataflow,
                    relaxed_dataflow=self.relaxed_dataflow,
                    assume_always_shared=self.assume_always_shared,
                    require_exclusive_intermediates=self.require_exclusive_intermediates,
                    require_all_intermediates=self.require_all_intermediates,
                    allow_intermediates_with_symbolic_size=self.allow_intermediates_with_symbolic_size,
                    consolidate_edges_only_if_not_extending=self.consolidate_edges_only_if_not_extending,
                    never_consolidate_edges=self.never_consolidate_edges,
                )
            )

            if self.partial_reduce_fusion:
                # Last: the Maps producing the reduced operand have fused into the Map feeding the Reduce by now.
                fusion_transforms.append(MapPartialReduceFusion())

        if self.perform_horizontal_map_fusion:
            # NOTE: If horizontal Map fusion is enable it is important that it runs after vertical
            #   Map fusion. The reason is that it has to check any possible Map pair. Thus, the
            #   number of Maps should be as small as possible.
            fusion_transforms.append(
                dftrans.MapFusionHorizontal(
                    only_inner_maps=self.only_inner_maps,
                    only_toplevel_maps=self.only_toplevel_maps,
                    only_if_common_ancestor=self.only_if_common_ancestor,
                    consolidate_edges_only_if_not_extending=self.consolidate_edges_only_if_not_extending,
                    never_consolidate_edges=self.never_consolidate_edges,
                )
            )

        explicit_cf = sdfg.root_sdfg.using_explicit_control_flow
        units: list[tuple[xf.PatternTransformation, list[PatternShape]]] = []
        for xform in fusion_transforms:
            if explicit_cf and not xform.__explicit_cf_compatible__:
                warnings.warn(
                    f"Map fusion is skipping {type(xform).__name__} due to incompatibility with "
                    "experimental control flow blocks."
                )
                continue
            units.append((xform, _pattern_shapes(xform)))

        fusions = [x for x, _ in units if isinstance(x, (dftrans.MapFusionVertical, dftrans.MapFusionHorizontal))]
        for xform in fusions:
            xform.changed_connectors_only = True

        def forget_probes() -> None:
            probe = mfhelper.FusionProbe()
            for xform in fusions:
                xform.probe = probe

        forget_probes()
        applied: AppliedMap = collections.defaultdict(list)
        # The probes between two fusions share the facts of each SDFG; ``_drain`` drops them at every fusion.
        with memoize_facts(sdfg):
            for _ in range(FUSE_ROUNDS):
                for cfg in sdfg.all_control_flow_regions(recursive=True):
                    for state_id, state in enumerate(cfg.nodes()):
                        if not isinstance(state, SDFGState):
                            continue
                        if self.align_step_equivalent_maps and align_step_equivalent_candidates(state):
                            forget_all_facts(sdfg)
                            forget_probes()
                        for xform, shapes in units:
                            self._drain(
                                xform,
                                shapes,
                                cfg,
                                state,
                                state_id,
                                pipeline_results,
                                applied,
                                forget_probes,
                            )
        for xform in fusions:
            xform.probe = None

        # Nothing fused means the SDFG is the one the caller passed in; validating THAT is the caller's
        #  contract (canonicalize: its own validate / validate_all), not a check of this pass's work.
        if applied and self.validate and (not self.validate_all):
            sdfg.validate()

        return applied or None

    def _drain(
        self,
        xform: xf.PatternTransformation,
        shapes: list[PatternShape],
        cfg: ControlFlowRegion,
        state: SDFGState,
        state_id: int,
        pipeline_results: dict[str, Any],
        applied: AppliedMap,
        forget_probes: Callable[[], None],
    ) -> None:
        """Apply ``xform`` in ``state`` until nothing matches there any more.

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
                for images in _induced_matches(state, pnodes, pedges):
                    if is_fusion and not same_space(images[0].map, images[-1].map):
                        continue
                    if tuple(images) in probed:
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
                    if self.validate_all:
                        validate_state(state, state_id, owner, initialized_transients=set(owner.arrays.keys()))
                    progress = fused = True
                    break
                if progress:
                    break
            if fused and not progress:
                probed.clear()
                progress, fused = True, False
