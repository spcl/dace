# Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
"""Contains functions related to pattern matching in transformations."""

import collections
import time
import warnings
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Any

import networkx as nx
from networkx.algorithms import isomorphism as iso

from dace import properties
from dace.config import Config
from dace.sdfg import SDFG, SDFGState
from dace.sdfg import graph as gr
from dace.sdfg import nodes as nd
from dace.sdfg.state import ControlFlowRegion
from dace.sdfg.validation import InvalidSDFGError
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation as xf


def _top_level_state_id(sdfg: SDFG, tcfg: ControlFlowRegion, match: xf.PatternTransformation) -> int | None:
    """
    The block ID of the state ``match`` applied to, for an ``InvalidSDFGError`` on ``sdfg``. The ID counts the blocks
    of ``tcfg``, so it only names a block of ``sdfg`` there; a multi-state transformation has no state (-1).
    """
    if tcfg is sdfg and match.state_id >= 0:
        return match.state_id
    return None


@dataclass
@properties.make_properties
class PatternMatchAndApply(ppl.Pass):
    """
    Applies a list of pattern-matching transformations in sequence. For every given transformation, matches the first
    pattern in the SDFG and applies it.
    """

    CATEGORY: str = "Helper"

    transformations = properties.ListProperty(
        element_type=xf.PatternTransformation,
        default=[],
        category="Parameters",
        desc="The list of transformations to apply",
    )

    permissive = properties.Property(
        dtype=bool,
        default=False,
        category="Applicability",
        desc="Whether to apply in permissive mode, i.e., apply in more cases where it may be unsafe.",
    )
    validate = properties.Property(
        dtype=bool,
        default=True,
        category="Diagnostics",
        desc="If True, validates the SDFG after all transformations have been applied.",
    )
    validate_all = properties.Property(
        dtype=bool,
        default=False,
        category="Diagnostics",
        desc="If True, validates the SDFG after each transformation applies.",
    )
    states = properties.ListProperty(
        element_type=SDFGState,
        default=None,
        allow_none=True,
        category="Applicability",
        desc="If not None, only applies transformations to the given states.",
    )

    print_report = properties.Property(
        dtype=bool,
        default=None,
        allow_none=True,
        category="Diagnostics",
        desc="Whether to show debug prints (or None to use configuration file).",
    )
    progress = properties.Property(
        dtype=bool,
        default=None,
        allow_none=True,
        category="Diagnostics",
        desc="Whether to show progress printouts (or None to use configuration file).",
    )

    def __init__(
        self,
        transformations: xf.PatternTransformation | Iterable[xf.PatternTransformation],
        permissive: bool = False,
        validate: bool = True,
        validate_all: bool = False,
        states: list[SDFGState] | None = None,
        print_report: bool | None = None,
        progress: bool | None = None,
    ) -> None:
        if isinstance(transformations, xf.TransformationBase):
            self.transformations = [transformations]
        else:
            self.transformations = list(transformations)

        # Precompute metadata on each transformation (how to apply it)
        self._metadata = get_transformation_metadata(self.transformations)

        self.permissive = permissive
        self.validate = validate
        self.validate_all = validate_all
        self.states = states
        self.print_report = print_report
        self.progress = progress

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return ppl.unique_dependencies(self.transformations)

    def modifies(self) -> ppl.Modifies:
        result = ppl.Modifies.Nothing
        for p in self.transformations:
            result |= p.modifies()
        return result

    def modified_elements(self, pass_retval: dict[str, list[Any]]) -> ppl.Modifies:
        # Only transformations that were applied modified the SDFG
        result = ppl.Modifies.Nothing
        for p in self.transformations:
            if pass_retval.get(type(p).__name__):
                result |= p.modifies()
        return result

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return any(p.should_reapply(modified) for p in self.transformations)

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[str, list[Any]]:
        applied_transformations = collections.defaultdict(list)

        # For every transformation in the list, find first match and apply
        for xform in self.transformations:
            if sdfg.root_sdfg.using_explicit_control_flow:
                if not xform.__explicit_cf_compatible__:
                    warnings.warn(
                        "Pattern matching is skipping transformation "
                        + xform.__class__.__name__
                        + " due to incompatibility with experimental control flow blocks. If the "
                        + "SDFG does not contain experimental blocks, ensure the top level SDFG does "
                        + "not have `SDFG.using_explicit_control_flow` set to True. If "
                        + xform.__class__.__name__
                        + " is compatible with experimental blocks, "
                        + "please annotate it with the class decorator "
                        + "`@dace.transformation.explicit_cf_compatible`. see "
                        + "`https://github.com/spcl/dace/wiki/Experimental-Control-Flow-Blocks` "
                        + "for more information."
                    )
                    continue

            # Find only the first match. No metadata: the cached one covers all transformations and would
            #  override `[xform]`.
            match = next(match_patterns(sdfg, [xform], permissive=self.permissive, states=self.states), None)
            if match is None:
                continue

            tcfg = sdfg.cfg_list[match.cfg_id]
            graph = tcfg.node(match.state_id) if match.state_id >= 0 else tcfg

            # Set previous pipeline results
            match._pipeline_results = pipeline_results
            match.permissive = self.permissive

            result = match.apply(graph, tcfg.sdfg)
            applied_transformations[type(match).__name__].append(result)
            if self.validate_all:
                sdfg.validate()

        # Nothing changed the SDFG when nothing applied, so there is nothing new to validate: the
        # pass assumes its input was already valid.
        if len(applied_transformations) == 0:
            return None

        if self.validate:
            sdfg.validate()

        if self.print_report or (self.print_report is None and Config.get_bool("debugprint")):
            print("Applied {}.".format(", ".join(["%d %s" % (len(v), k) for k, v in applied_transformations.items()])))

        return applied_transformations


@dataclass
@properties.make_properties
class PatternMatchAndApplyRepeated(PatternMatchAndApply):
    """
    A fixed-point pipeline that applies a list of pattern-matching transformations in repeated succession until no
    more transformations match. The order in which the transformations are applied is configurable (through
    ``order_by_transformation`` or ``order_by_state``).
    """

    CATEGORY: str = "Helper"

    order_by_transformation = properties.Property(
        dtype=bool, default=False, category="Parameters", desc="Whether or not to order by transformation."
    )
    order_by_state = properties.Property(
        dtype=bool,
        default=False,
        category="Parameters",
        desc="Apply the transformations to one state until none match before continuing with the next state, instead of "
        "searching the entire SDFG again after each application. Requires single-state transformations that do not "
        "remove states.",
    )

    def __init__(
        self,
        transformations: xf.PatternTransformation | Iterable[xf.PatternTransformation],
        permissive: bool = False,
        validate: bool = True,
        validate_all: bool = False,
        states: list[SDFGState] | None = None,
        print_report: bool | None = None,
        progress: bool | None = None,
        order_by_transformation: bool = False,
        order_by_state: bool = False,
    ) -> None:
        super().__init__(transformations, permissive, validate, validate_all, states, print_report, progress)
        if order_by_state and order_by_transformation:
            raise ValueError("Cannot order by both state and transformation")
        if order_by_state and not all(isinstance(each, xf.SingleStateTransformation) for each in self.transformations):
            raise ValueError("Only single-state transformations can be ordered by state")
        self.order_by_transformation = order_by_transformation
        self.order_by_state = order_by_state

    # Helper function for applying and validating a transformation
    def _apply_and_validate(
        self,
        match: xf.PatternTransformation,
        sdfg: SDFG,
        start: float,
        pipeline_results: dict[str, Any],
        applied_transformations: dict[str, Any],
    ):
        tcfg = sdfg.cfg_list[match.cfg_id]
        graph = tcfg.node(match.state_id) if match.state_id >= 0 else tcfg

        # Set previous pipeline results
        match._pipeline_results = pipeline_results
        match.permissive = self.permissive

        if self.validate_all:
            match_name = match.print_match(tcfg)

        applied_transformations[type(match).__name__].append(match.apply(graph, tcfg.sdfg))
        if self.progress or (self.progress is None and (time.time() - start) > 5):
            print(
                "Applied {}.\r".format(", ".join(["%d %s" % (len(v), k) for k, v in applied_transformations.items()])),
                end="",
            )
        if self.validate_all:
            try:
                sdfg.validate()
            except InvalidSDFGError as err:
                raise InvalidSDFGError(
                    f"Validation failed after applying {match_name}. {type(err).__name__}: {err}",
                    sdfg,
                    _top_level_state_id(sdfg, tcfg, match),
                ) from err

    def _apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any], apply_once: bool) -> dict[str, list[Any]]:
        """
        Internal apply pass method that can run once through the graph or repeatedly.
        """
        if self.progress is None and not Config.get_bool("progress"):
            self.progress = False

        start = time.time()

        applied_transformations = collections.defaultdict(list)
        xforms = self.transformations
        match: xf.PatternTransformation | None = None

        # Ensure transformations are unique
        if len(xforms) != len(set(xforms)):
            raise ValueError("Transformation set must be unique")

        if self.order_by_transformation:
            applied_anything = True
            while applied_anything:
                applied_anything = False
                for xform in xforms:
                    if sdfg.root_sdfg.using_explicit_control_flow:
                        if not xform.__explicit_cf_compatible__:
                            warnings.warn(
                                "Pattern matching is skipping transformation "
                                + xform.__class__.__name__
                                + " due to incompatibility with experimental control flow blocks. If the "
                                + "SDFG does not contain experimental blocks, ensure the top level SDFG does "
                                + "not have `SDFG.using_explicit_control_flow` set to True. If "
                                + xform.__class__.__name__
                                + " is compatible with experimental blocks, "
                                + "please annotate it with the class decorator "
                                + "`@dace.transformation.explicit_cf_compatible`. see "
                                + "`https://github.com/spcl/dace/wiki/Experimental-Control-Flow-Blocks` "
                                + "for more information."
                            )
                            continue

                    applied = True
                    while applied:
                        applied = False
                        matched_pattern = next(
                            # We pass 'metadata=None' here to ensure that the pattern matching does not rely on
                            #  the cached order of transformations.
                            match_patterns(
                                sdfg, permissive=self.permissive, patterns=[xform], states=self.states, metadata=None
                            ),
                            None,
                        )
                        if matched_pattern is not None:
                            self._apply_and_validate(
                                matched_pattern, sdfg, start, pipeline_results, applied_transformations
                            )
                            match = matched_pattern
                            applied = True
                            applied_anything = True

                if apply_once:
                    break
        elif self.order_by_state:
            applied = True
            while applied:
                applied = False
                for region in list(sdfg.all_control_flow_regions(recursive=True)):
                    for state in region.nodes():
                        if not isinstance(state, SDFGState) or (self.states is not None and state not in self.states):
                            continue
                        while True:
                            matched_pattern = next(
                                match_patterns(
                                    sdfg,
                                    permissive=self.permissive,
                                    patterns=xforms,
                                    states=[state],
                                    metadata=self._metadata,
                                    regions=[region],
                                ),
                                None,
                            )
                            if matched_pattern is None:
                                break
                            self._apply_and_validate(
                                matched_pattern, sdfg, start, pipeline_results, applied_transformations
                            )
                            match = matched_pattern
                            applied = True
        else:
            applied = True
            while applied:
                applied = False
                matched_pattern = next(
                    match_patterns(
                        sdfg, permissive=self.permissive, patterns=xforms, states=self.states, metadata=self._metadata
                    ),
                    None,
                )
                if matched_pattern is not None:
                    self._apply_and_validate(matched_pattern, sdfg, start, pipeline_results, applied_transformations)
                    match = matched_pattern
                    applied = True

        # Nothing changed the SDFG when nothing applied, so there is nothing new to validate: the
        # pass assumes its input was already valid.
        if len(applied_transformations) == 0:
            return None

        if self.validate:
            try:
                sdfg.validate()
            except InvalidSDFGError as err:
                # `match` is the last applied transformation. `print_match()` needs the control flow region
                #  it belongs to, not this pass.
                assert match is not None
                tcfg = sdfg.cfg_list[match.cfg_id]
                raise InvalidSDFGError(
                    f"Validation failed after applying {match.print_match(tcfg)}. {type(err).__name__}: {err}",
                    sdfg,
                    _top_level_state_id(sdfg, tcfg, match),
                ) from err

        return applied_transformations

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[str, list[Any]]:
        return self._apply_pass(sdfg, pipeline_results, apply_once=False)


@dataclass
@properties.make_properties
class PatternApplyOnceEverywhere(PatternMatchAndApplyRepeated):
    """
    A pass pipeline that applies all given transformations once, in every location that their pattern matched.
    If match condition becomes False (e.g., as a result of applying a transformation), the transformation is not
    applied on that location.
    """

    CATEGORY: str = "Helper"

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[str, list[Any]]:
        return self._apply_pass(sdfg, pipeline_results, apply_once=True)


def collapse_multigraph_to_nx(graph: gr.MultiDiGraph | gr.OrderedMultiDiGraph) -> nx.DiGraph:
    """Collapses a directed multigraph into a networkx directed graph.

    In the output directed graph, each node is a number, which contains
    itself as node_data['node'], while each edge contains a list of the
    data from the original edges as its attribute (edge_data[0...N]).

    :param graph: Directed multigraph object to be collapsed.
    :return: Collapsed directed graph object.
    """

    # Create the digraph nodes.
    digraph_nodes: list[tuple[int, dict[str, nd.Node]]] = [None] * graph.number_of_nodes()
    node_id = {}
    for i, node in enumerate(graph.nodes()):
        digraph_nodes[i] = (i, {"node": node})
        node_id[node] = i

    # Create the digraph edges.
    digraph_edges = {}
    for edge in graph.edges():
        src = node_id[edge.src]
        dest = node_id[edge.dst]

        if (src, dest) in digraph_edges:
            edge_num = len(digraph_edges[src, dest])
            digraph_edges[src, dest].update({edge_num: edge.data})
        else:
            digraph_edges[src, dest] = {0: edge.data}

    # Create the digraph
    result = nx.DiGraph()
    result.add_nodes_from(digraph_nodes)
    result.add_edges_from(digraph_edges)

    return result


def type_match(graph_node, pattern_node):
    """Checks whether the node types of the inputs match.

    :param graph_node: First node (in matched graph).
    :param pattern_node: Second node (in pattern subgraph).
    :return: True if the object types of the nodes match, False otherwise.
    :raise TypeError: When at least one of the inputs is not a dictionary
                      or does not have a 'node' attribute.
    :raise KeyError: When at least one of the inputs is a dictionary,
                     but does not have a 'node' key.
    """
    if isinstance(pattern_node["node"], xf.PatternNode):
        return isinstance(graph_node["node"], pattern_node["node"].node)
    return isinstance(graph_node["node"], type(pattern_node["node"]))


def type_or_class_match(node_a, node_b):
    """
    Checks whether `node_a` is an instance of the same type as `node_b`, or
    if either `node_a`/`node_b` is a type and the other is an instance of that
    type. This is used in subgraph matching to allow the subgraph pattern to
    be either a graph of instantiated nodes, or node types.

    :param node_a: First node.
    :param node_b: Second node.
    :return: True if the object types of the nodes match according to the
             description, False otherwise.
    :raise TypeError: When at least one of the inputs is not a dictionary
                        or does not have a 'node' attribute.
    :raise KeyError: When at least one of the inputs is a dictionary,
                        but does not have a 'node' key.
    :see: enumerate_matches
    """
    if isinstance(node_b["node"], type):
        return issubclass(type(node_a["node"]), node_b["node"])
    elif isinstance(node_a["node"], type):
        return issubclass(type(node_b["node"]), node_a["node"])
    elif isinstance(node_b["node"], xf.PatternNode):
        return isinstance(node_a["node"], node_b["node"].node)
    elif isinstance(node_a["node"], xf.PatternNode):
        return isinstance(node_b["node"], node_a["node"].node)
    return isinstance(node_a["node"], type(node_b["node"]))


def _try_to_match_transformation(
    graph: ControlFlowRegion | SDFGState,
    collapsed_graph: nx.DiGraph,
    subgraph: dict[int, int],
    sdfg: SDFG,
    xform: xf.PatternTransformation | type[xf.PatternTransformation],
    expr_idx: int,
    nxpattern: nx.DiGraph,
    state_id: int,
    permissive: bool,
    options: dict[str, Any],
) -> xf.PatternTransformation | None:
    """
    Helper function that tries to instantiate a pattern match into a
    transformation object.
    """
    # `collapse_multigraph_to_nx` numbers the nodes in the order of `graph.nodes()`, so the index of
    # a node in the collapsed graph is its node ID; `graph.node_id` would find it by a linear scan.
    subgraph = {nxpattern.nodes[j]["node"]: i for i, j in subgraph.items()}

    try:
        if isinstance(xform, xf.PatternTransformation):
            match = xform
        else:  # Construct directly from type with options
            opts = options or {}
            try:
                match = xform(**opts)
            except TypeError:
                # Backwards compatibility, transformation does not support ctor arguments
                match = xform()
                # Set manually
                for oname, oval in opts.items():
                    setattr(match, oname, oval)

        if sdfg.root_sdfg.using_explicit_control_flow:
            if not match.__explicit_cf_compatible__:
                warnings.warn(
                    "Pattern matching is skipping transformation "
                    + match.__class__.__name__
                    + " due to incompatibility with experimental control flow blocks. If the "
                    + "SDFG does not contain experimental blocks, ensure the top level SDFG does "
                    + "not have `SDFG.using_explicit_control_flow` set to True. If "
                    + match.__class__.__name__
                    + " is compatible with experimental blocks, "
                    + "please annotate it with the class decorator "
                    + "`@dace.transformation.explicit_cf_compatible`. see "
                    + "`https://github.com/spcl/dace/wiki/Experimental-Control-Flow-Blocks` "
                    + "for more information."
                )
                return None

        cfg_id = graph.parent_graph.cfg_id if isinstance(graph, SDFGState) else graph.cfg_id
        match.setup_match(sdfg, cfg_id, state_id, subgraph, expr_idx, options=options)
        match_found = match.can_be_applied(graph, expr_idx, sdfg, permissive=permissive)
    except Exception as e:
        if Config.get_bool("optimizer", "match_exception"):
            raise
        if not isinstance(xform, type):
            xft = type(xform)
        else:
            xft = xform
        print(f"WARNING: {xft.__name__}::can_be_applied triggered a {e.__class__.__name__} exception: {e}")
        return None

    if match_found:
        return match

    return None


TransformationData = list[tuple[type[xf.PatternTransformation], int, nx.DiGraph, Callable, dict[str, Any]]]
PatternMetadataType = tuple[TransformationData, TransformationData]


def get_transformation_metadata(
    patterns: list[type[xf.PatternTransformation]], options: list[dict[str, Any]] | None = None
) -> PatternMetadataType:
    """
    Collect all transformation expressions and metadata once, for use when
    applying transformations repeatedly.

    :param patterns: PatternTransformation type (or list thereof) to compute.
    :param options: An optional list of transformation parameter dictionaries.
    :return: A tuple of inter-state and single-state pattern matching
             transformations.
    """
    if options is None:
        options = [None] * len(patterns)

    singlestate_transformations: TransformationData = []
    interstate_transformations: TransformationData = []
    for pattern, opts in zip(patterns, options):
        # Find if the transformation is inter-state
        is_interstate = isinstance(pattern, xf.MultiStateTransformation) or (
            isinstance(pattern, type) and issubclass(pattern, xf.MultiStateTransformation)
        )
        for i, expr in enumerate(pattern.expressions()):
            # Make a networkx-version of the match subgraph
            nxpattern = collapse_multigraph_to_nx(expr)
            if len(nxpattern.nodes) == 1:
                matcher = _node_matcher
            elif len(nxpattern.nodes) == 2 and len(nxpattern.edges) == 1:
                matcher = _edge_matcher
            elif len(nxpattern.nodes) == 2 and len(nxpattern.edges) == 0:
                matcher = _unconnected_pair_matcher
            else:
                matcher = _subgraph_isomorphism_matcher

            if is_interstate:
                interstate_transformations.append((pattern, i, nxpattern, matcher, opts))
            else:
                singlestate_transformations.append((pattern, i, nxpattern, matcher, opts))

    return interstate_transformations, singlestate_transformations


def _subgraph_isomorphism_matcher(digraph, nxpattern, node_pred, edge_pred):
    """Match based on the VF2 algorithm for general SI."""
    # A subgraph isomorphism maps pattern nodes (and hence edges) injectively, so a graph with fewer nodes or edges
    # than the pattern cannot match. Checking this first avoids setting up the matcher for, e.g., small regions.
    if (
        digraph.number_of_nodes() < nxpattern.number_of_nodes()
        or digraph.number_of_edges() < nxpattern.number_of_edges()
    ):
        return
    graph_matcher = iso.DiGraphMatcher(digraph, nxpattern, node_match=node_pred, edge_match=edge_pred)
    yield from graph_matcher.subgraph_isomorphisms_iter()


def _node_matcher(digraph, nxpattern, node_pred, edge_pred):
    """Match individual nodes."""
    pnid = next(iter(nxpattern))
    pnode = nxpattern.nodes[pnid]

    for nid in digraph:
        if node_pred(digraph.nodes[nid], pnode):
            yield {nid: pnid}


def _unconnected_pair_matcher(digraph, nxpattern, node_pred, edge_pred):
    """Match two pattern nodes that are not connected by an edge.

    Yields the same matches in the same order as ``_subgraph_isomorphism_matcher``, whose
    subgraph isomorphisms are induced: ordered pairs of distinct nodes that satisfy the node
    predicate, are not adjacent in either direction and have no self-edge. VF2 runs its
    feasibility test on every graph node for the second pattern node, once per candidate for
    the first, which dominates the matching time on large states.
    """
    first, second = nxpattern
    first_pattern_node = nxpattern.nodes[first]
    second_pattern_node = nxpattern.nodes[second]

    def candidates(pattern_node):
        return [
            nid for nid in digraph if node_pred(digraph.nodes[nid], pattern_node) and not digraph.has_edge(nid, nid)
        ]

    second_candidates = candidates(second_pattern_node)
    for u in candidates(first_pattern_node):
        for v in second_candidates:
            if u is not v and not digraph.has_edge(u, v) and not digraph.has_edge(v, u):
                yield {u: first, v: second}


def _edge_matcher(digraph, nxpattern, node_pred, edge_pred):
    """Match individual edges."""
    pedge = next(iter(nxpattern.edges))
    pu = nxpattern.nodes[pedge[0]]
    pv = nxpattern.nodes[pedge[1]]

    if edge_pred is None:
        for u, v in digraph.edges:
            if node_pred(digraph.nodes[u], pu) and node_pred(digraph.nodes[v], pv):
                if u is v:  # Skip self-edges
                    continue
                yield {u: pedge[0], v: pedge[1]}
    else:
        for u, v in digraph.edges:
            if (
                node_pred(digraph.nodes[u], pu)
                and node_pred(digraph.nodes[v], pv)
                and edge_pred(digraph.edges[u, v], nxpattern.edges[pedge])
            ):
                if u is v:  # Skip self-edges
                    continue
                yield {u: pedge[0], v: pedge[1]}


def match_patterns(
    sdfg: SDFG,
    patterns: type[xf.PatternTransformation] | list[type[xf.PatternTransformation]],
    node_match: Callable[[Any, Any], bool] = type_match,
    edge_match: Callable[[Any, Any], bool] | None = None,
    permissive: bool = False,
    metadata: PatternMetadataType | None = None,
    states: list[SDFGState] | None = None,
    options: list[dict[str, Any]] | None = None,
    regions: Iterable[ControlFlowRegion] | None = None,
):
    """Returns a generator of Transformations that match the input SDFG.
    Ordered by SDFG ID.

    :param sdfg: The SDFG to match in.
    :param patterns: PatternTransformation type (or list thereof) to match.
    :param node_match: Function for checking whether two nodes match.
    :param edge_match: Function for checking whether two edges match.
    :param permissive: Match transformations in permissive mode.
    :param metadata: Transformation metadata that can be reused.
    :param states: If given, only tries to match single-state
                   transformations on this list.
    :param options: An optional iterable of transformation parameter
                    dictionaries.
    :param regions: If given, only searches in these control flow regions, instead of in all regions of the SDFG and its
                    nested SDFGs.
    :return: A list of PatternTransformation objects that match.
    """

    if isinstance(patterns, type):
        patterns = [patterns]
    if isinstance(options, dict):
        options = [options]

    # Collect transformation metadata
    if metadata is not None:
        # Transformation metadata can be evaluated once per apply loop
        interstate_transformations, singlestate_transformations = metadata
    else:
        # Otherwise, precompute all transformation data once
        (interstate_transformations, singlestate_transformations) = get_transformation_metadata(patterns, options)

    # Collect SDFG and nested SDFGs
    cfrs = regions if regions is not None else sdfg.all_control_flow_regions(recursive=True)

    cyclic_patterns = {
        id(nxpattern)
        for _, _, nxpattern, _, _ in interstate_transformations
        if not nx.is_directed_acyclic_graph(nxpattern)
    }

    # Try to find transformations on each SDFG
    for cfr in cfrs:
        ###################################
        # Match inter-state transformations
        # A pattern with a cycle, such as a loop, does not match an acyclic graph
        is_acyclic = len(cyclic_patterns) > 0 and nx.is_directed_acyclic_graph(cfr.nx)
        possible = [
            each
            for each in interstate_transformations
            if len(each[2]) <= cfr.number_of_nodes() and not (is_acyclic and id(each[2]) in cyclic_patterns)
        ]
        if possible:
            # Collapse multigraph into directed graph in order to use VF2
            digraph = collapse_multigraph_to_nx(cfr)

        for xform, expr_idx, nxpattern, matcher, opts in possible:
            for subgraph in matcher(digraph, nxpattern, node_match, edge_match):
                match = _try_to_match_transformation(
                    cfr, digraph, subgraph, cfr.sdfg, xform, expr_idx, nxpattern, -1, permissive, opts
                )
                if match is not None:
                    yield match

        ####################################
        # Match single-state transformations
        if len(singlestate_transformations) == 0:
            continue
        for state_id, state in enumerate(cfr.nodes()):
            if not isinstance(state, SDFGState) or (states is not None and state not in states):
                continue

            # Collapse multigraph into directed graph in order to use VF2
            digraph = collapse_multigraph_to_nx(state)

            for xform, expr_idx, nxpattern, matcher, opts in singlestate_transformations:
                for subgraph in matcher(digraph, nxpattern, node_match, edge_match):
                    match = _try_to_match_transformation(
                        state, digraph, subgraph, cfr.sdfg, xform, expr_idx, nxpattern, state_id, permissive, opts
                    )
                    if match is not None:
                        yield match


def enumerate_matches(
    sdfg: SDFG, pattern: gr.Graph, node_match=type_or_class_match, edge_match=None
) -> Iterator[gr.SubgraphView]:
    """
    Returns a generator of subgraphs that match the given subgraph pattern.

    :param sdfg: The SDFG to search in.
    :param pattern: A subgraph to look for.
    :param node_match: An optional function to use for matching nodes.
    :param node_match: An optional function to use for matching edges.
    :return: Yields SDFG subgraph view objects.
    """
    if len(pattern.nodes()) == 0:
        raise ValueError("Subgraph pattern cannot be empty")

    # Find if the subgraph is within states or SDFGs
    is_interstate = isinstance(pattern.node(0), SDFGState) or (
        isinstance(pattern.node(0), type) and pattern.node(0) is SDFGState
    )

    # Collapse multigraphs into directed graphs
    pattern_digraph = collapse_multigraph_to_nx(pattern)

    # Find matches in all SDFGs and nested SDFGs
    for graph in sdfg.all_sdfgs_recursive():
        if is_interstate:
            graph_matcher = iso.DiGraphMatcher(
                collapse_multigraph_to_nx(graph), pattern_digraph, node_match=node_match, edge_match=edge_match
            )
            for subgraph in graph_matcher.subgraph_isomorphisms_iter():
                yield gr.SubgraphView(graph, [graph.node(i) for i in subgraph.keys()])
        else:
            for state in graph.nodes():
                graph_matcher = iso.DiGraphMatcher(
                    collapse_multigraph_to_nx(state), pattern_digraph, node_match=node_match, edge_match=edge_match
                )
                for subgraph in graph_matcher.subgraph_isomorphisms_iter():
                    yield gr.SubgraphView(state, [state.node(i) for i in subgraph.keys()])
