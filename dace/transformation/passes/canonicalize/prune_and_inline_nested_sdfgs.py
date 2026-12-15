# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Prune dead connectors and inline single-state nested SDFGs, in the order the matcher applied them."""

from dataclasses import dataclass, field
from typing import Any

from dace import SDFG
from dace.config import Config
from dace.ordered import OrderedSet
from dace.properties import Property, make_properties
from dace.sdfg import nodes
from dace.sdfg.propagation import propagate_memlets_state
from dace.sdfg.state import AbstractControlFlowRegion, ControlFlowRegion, SDFGState, SymbolResolver
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.dataflow import PruneConnectors
from dace.transformation.interstate import InlineSDFG
from dace.transformation.interstate.multistate_inline import InlineMultistateSDFG

#: A transformation and the pattern node its single-node expression binds.
Probe = tuple[transformation.SingleStateTransformation, transformation.PatternNode]

#: An accepted candidate: the transformation, the state it applies in, and the nested SDFG node.
Candidate = tuple[transformation.SingleStateTransformation, SDFGState, nodes.NestedSDFG]


def ancestor_blocks(state: SDFGState) -> list[Any]:
    """``state``'s enclosing regions and states up to the root, crossing nested-SDFG boundaries."""
    chain: list[Any] = []
    block: Any = state.parent_graph
    while block is not None:
        chain.append(block)
        block = block.parent if isinstance(block, SDFG) else block.parent_graph
    return chain


@dataclass(slots=True)
class Walk:
    """One fixpoint's probes and the refusals still known to hold."""

    probes: list[Probe]
    #: States whose every candidate was refused, with their nested SDFG nodes in node order.
    clean_states: dict[SDFGState, list[nodes.NestedSDFG]] = field(default_factory=dict)
    #: Regions with no accepted candidate in their states or child regions.
    clean_regions: OrderedSet[ControlFlowRegion] = field(default_factory=OrderedSet)

    def first_accepted(self, region: ControlFlowRegion) -> Candidate | None:
        if region in self.clean_regions:
            return None
        blocks = region.nodes()
        for block in blocks:
            if isinstance(block, SDFGState) and block not in self.clean_states:
                candidate = self.first_accepted_in_state(block)
                if candidate is not None:
                    return candidate
        for block in blocks:
            if isinstance(block, SDFGState):
                for node in self.clean_states[block]:
                    # ``all_control_flow_regions`` recurses on ``if node.sdfg:``, false for a node-less SDFG.
                    if node.sdfg is None or node.sdfg.number_of_nodes() == 0:
                        continue
                    candidate = self.first_accepted(node.sdfg)
                    if candidate is not None:
                        return candidate
            elif isinstance(block, AbstractControlFlowRegion):
                candidate = self.first_accepted(block)
                if candidate is not None:
                    return candidate
        self.clean_regions.add(region)
        return None

    def first_accepted_in_state(self, state: SDFGState) -> Candidate | None:
        nested = [node for node in state.nodes() if isinstance(node, nodes.NestedSDFG)]
        for xform, pattern_node in self.probes:
            for node in nested:
                if accepts(xform, pattern_node, state, node):
                    return xform, state, node
        self.clean_states[state] = nested
        return None

    def forget(self, blocks: list[Any]) -> None:
        for block in blocks:
            self.clean_regions.discard(block)
            self.clean_states.pop(block, None)


def accepts(
    xform: transformation.SingleStateTransformation,
    pattern_node: transformation.PatternNode[nodes.NestedSDFG],
    state: SDFGState,
    node: nodes.NestedSDFG,
) -> bool:
    owner = state.sdfg
    # Bound by node OBJECT: ``PatternNode.__get__`` returns a non-int as-is, so no node index is resolved.
    xform.setup_match(owner, 0, -1, {pattern_node: node}, 0, override=True)
    try:
        return xform.can_be_applied(state, 0, owner, permissive=False)
    except Exception as exception:
        if Config.get_bool("optimizer", "match_exception"):
            raise
        print(
            f"WARNING: {type(xform).__name__}::can_be_applied triggered a "
            f"{type(exception).__name__} exception: {exception}"
        )
        return False


@make_properties
@transformation.explicit_cf_compatible
class PruneAndInlineNestedSDFGs(ppl.Pass):
    """Apply ``PruneConnectors`` and ``InlineSDFG`` at every nested SDFG they accept, to a fixpoint."""

    CATEGORY: str = "Canonicalization"

    multistate = Property(
        dtype=bool,
        default=False,
        desc="Also apply ``InlineMultistateSDFG``, ahead of ``InlineSDFG`` as ``InlineSDFGs`` does.",
    )

    def __init__(self, multistate: bool = False) -> None:
        super().__init__()
        self.multistate = multistate

    def modifies(self) -> ppl.Modifies:
        return PruneConnectors().modifies() | InlineSDFG().modifies()

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return PruneConnectors().should_reapply(modified) or InlineSDFG().should_reapply(modified)

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Prune and inline until neither transformation accepts a nested SDFG of ``sdfg``; a state that inlined a body
        inside a scope has its memlets propagated (the scope's outer memlets summarized the nested SDFG)."""
        inline = InlineSDFG()
        inline.connector_names = {}
        probes: list[Probe] = [(PruneConnectors(), PruneConnectors.nsdfg), (inline, InlineSDFG.nested_sdfg)]
        if self.multistate:
            probes.insert(1, (InlineMultistateSDFG(), InlineMultistateSDFG.nested_sdfg))
        walk = Walk(probes)
        applied = 0
        #: The states a nested SDFG was inlined into a scope of.
        scoped: OrderedSet[SDFGState] = OrderedSet()
        candidate = walk.first_accepted(sdfg)
        while candidate is not None:
            xform, state, node = candidate
            dirty = ancestor_blocks(state)
            dirty.append(state)
            entry = state.entry_node(node)
            if isinstance(xform, InlineSDFG) and entry is not None:
                scoped.add(state)
            if isinstance(xform, InlineMultistateSDFG):
                # The nest's blocks move into the parent, whose descriptors they then read: only they are re-judged
                dirty.extend(node.sdfg.all_control_flow_blocks(recursive=True))
                dirty.extend(node.sdfg.all_control_flow_regions(recursive=True))
            xform.permissive = False
            xform.apply(state, state.sdfg)
            applied += 1
            walk.forget(dirty)
            if isinstance(xform, InlineMultistateSDFG):
                inline.connector_names.clear()
            candidate = walk.first_accepted(sdfg)
        # Only memlets change here, under which a resolver stays valid
        symbols = SymbolResolver()
        for state in scoped:
            if state.sdfg is not None and state in state.parent_graph.nodes():
                # The inlined body brought its scopes and nests in with the memlets they held, which may name a scope
                # parameter (a lane-narrowed map's, ``MoveLoopIntoMap``): the scope's outer memlets alone lift it out
                propagate_memlets_state(state.sdfg, state, symbols)
        # No validation here: the pipeline's ``validate`` / ``validate_all`` own it, as they did for the wrapper, and
        # validation is not read-only (``Fill.validate`` drops an unwired value connector).
        return applied or None
