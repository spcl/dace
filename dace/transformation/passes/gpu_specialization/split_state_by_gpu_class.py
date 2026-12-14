# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Splits mixed-class states into class-pure CPU / GPU / CPU states for the single-stream schedule.

Independent CPU components and the CPU prefixes of mixed ``[CPU?, GPU, CPU?]`` components lift into a new
predecessor state; lifting the GPU middle out leaves the CPU suffix in the original state. Interleaved patterns
(``GPU -> CPU -> GPU``, cycles, ``MIXED`` interior nodes) are refused.
"""

from typing import Any

from ordered_set import OrderedSet

from dace import SDFG, SDFGState
from dace.sdfg import nodes
from dace.sdfg.graph import SubgraphView
from dace.sdfg.utils import dfs_topological_sort
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.helpers import state_fission
from dace.transformation.passes.gpu_specialization.helpers.gpu_helpers import (
    NodeKind,
    classify_node,
    fold_kinds,
    is_stream_wiring_applied,
    weakly_connected_node_sets,
)
from dace.transformation.passes.insert_explicit_copies import InsertExplicitCopies

#: A mixed WCC as ``(cpu_prefix, gpu_middle, cpu_suffix)``.
Chain = tuple[list[nodes.Node], list[nodes.Node], list[nodes.Node]]

#: The band sequences a mixed WCC may have (the kinds of its bands in topological order, :func:`group_into_bands`),
#: mapped to the band index that fills each part of its :data:`Chain` ``(cpu_prefix, gpu_middle, cpu_suffix)``; -1
#: leaves that part empty. Any other sequence (two GPU bands, or a CPU band between them) is not split.
CHAIN_SHAPES = {
    # host work, then GPU work: band 0 is the prefix, band 1 the middle, no suffix
    (NodeKind.CPU, NodeKind.GPU): (0, 1, -1),
    # GPU work, then host work that reads its results: no prefix, band 0 the middle, band 1 the suffix
    (NodeKind.GPU, NodeKind.CPU): (-1, 0, 1),
    # host work on both sides of the GPU work: one band per part
    (NodeKind.CPU, NodeKind.GPU, NodeKind.CPU): (0, 1, 2),
}


def wcc_kind(wcc: set[nodes.Node], sdfg: SDFG, state: SDFGState) -> NodeKind:
    """The kind of a weakly connected component: its nodes' kinds folded."""
    return fold_kinds(classify_node(n, sdfg, state) for n in wcc)


def group_into_bands(order: list[nodes.Node], kinds: dict[nodes.Node, NodeKind]) -> list[list]:
    """Group consecutive same-class nodes into ``[kind, nodes]`` bands; a neutral node joins the current band."""
    bands: list[list] = []
    for n in order:
        k = kinds[n]
        if bands and (k in (NodeKind.NEUTRAL, bands[-1][0]) or bands[-1][0] == NodeKind.NEUTRAL):
            if bands[-1][0] == NodeKind.NEUTRAL:
                bands[-1][0] = k
            bands[-1][1].append(n)
        else:
            bands.append([k, [n]])
    return bands


def chain_bands(wcc: set[nodes.Node], sdfg: SDFG, state: SDFGState) -> Chain | None:
    """Partition a mixed component into ``(cpu_prefix, gpu_middle, cpu_suffix)``, or ``None`` if it has a ``MIXED``
    node, one class only or more alternations (``state_fission`` duplicates the neutral nodes at the cut)."""
    kinds: dict[nodes.Node, NodeKind] = {n: classify_node(n, sdfg, state) for n in wcc}
    if NodeKind.MIXED in kinds.values():
        return None
    roots = [n for n in wcc if all(e.src not in wcc for e in state.in_edges(n))]
    order = list(dfs_topological_sort(SubgraphView(state, list(wcc)), sources=roots))
    bands = [b for b in group_into_bands(order, kinds) if b[0] != NodeKind.NEUTRAL]
    shape = CHAIN_SHAPES.get(tuple(b[0] for b in bands))
    if shape is None:
        return None
    return tuple(bands[i][1] if i >= 0 else [] for i in shape)


def lift(state: SDFGState, to_lift: OrderedSet, label: str) -> None:
    """Moves ``to_lift`` into a new state before ``state``."""
    if to_lift:
        state_fission(SubgraphView(state, list(to_lift)), label=label, allow_isolated_nodes=False)


@transformation.explicit_cf_compatible
class SplitStateByGPUClass(ppl.Pass):
    """Lift CPU work out of mixed-class root states to before and after the GPU work, with up to two fissions.

    :class:`AutoGPUStreamScheduler` synchronizes between states. A state that mixes host and GPU work needs waits
    inside it instead, so this pass moves the host work into its own state; a state it refuses waits inside.
    """

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.States

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> set[type]:
        # Requires GPU copies as ``CopyLibraryNode``s
        return {InsertExplicitCopies}

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[str, int] | None:
        """Splits every mixed root state it can; returns ``{"states_split": n}``, or None if it split none or the
        SDFG is already wired."""
        if is_stream_wiring_applied(sdfg):
            return None
        # Root states only: the scheduler classifies loops, conditionals and nested SDFGs as a whole.
        states_split = sum(
            1 for block in list(sdfg.nodes()) if isinstance(block, SDFGState) and self.split_one_state(block, sdfg)
        )
        return {"states_split": states_split} if states_split else None

    @staticmethod
    def split_one_state(state: SDFGState, sdfg: SDFG) -> bool:
        """Lifts the host work of ``state`` before and after its GPU work; False if refused or nothing to split."""
        cpu_wccs, prefixes = OrderedSet(), OrderedSet()
        gpu_wccs, middles = OrderedSet(), OrderedSet()
        has_suffix = False
        for wcc in weakly_connected_node_sets(state):
            kind = wcc_kind(wcc, sdfg, state)
            if kind == NodeKind.MIXED:
                # A mixed component that does not decompose as [CPU?, GPU, CPU?] refuses the state.
                chain = chain_bands(wcc, sdfg, state)
                if chain is None:
                    return False
                prefixes.update(chain[0])
                middles.update(chain[1])
                has_suffix = has_suffix or bool(chain[2])
            elif kind == NodeKind.CPU:
                cpu_wccs.update(wcc)
            elif kind == NodeKind.GPU:
                gpu_wccs.update(wcc)
            # A NEUTRAL component (access nodes only) stays in the state
        before, gpu = cpu_wccs | prefixes, gpu_wccs | middles
        if not gpu or not (before or has_suffix):
            return False
        lift(state, before, f"{state.label}_cpu_before")
        if has_suffix:
            lift(state, gpu, f"{state.label}_gpu_middle")
        return True
