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


def _reachable(seeds: set[nodes.Node], step) -> set[nodes.Node]:
    """``seeds`` and every node reachable from them via ``step``."""
    seen = set(seeds)
    stack = list(seeds)
    while stack:
        for nxt in step(stack.pop()):
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return seen


def _close_scope_exits(state: SDFGState, group: set[nodes.Node]) -> set[nodes.Node]:
    """Includes the matching exit node of every scope entry in ``group``."""
    out = set(group)
    for node in group:
        if isinstance(node, nodes.EntryNode):
            out.add(state.exit_node(node))
    return out


def chain_bands(wcc: set[nodes.Node], sdfg: SDFG, state: SDFGState) -> Chain | None:
    """Partition a mixed component into ``(cpu_prefix, gpu_middle, cpu_suffix)`` by graph reachability, or ``None`` if
    it has a ``MIXED`` node, one class only, or a ``GPU -> ... -> CPU -> ... -> GPU`` interleaving."""
    kinds: dict[nodes.Node, NodeKind] = {n: classify_node(n, sdfg, state) for n in wcc}
    if NodeKind.MIXED in kinds.values():
        return None
    gpu_core = {n for n in wcc if kinds[n] == NodeKind.GPU}
    if not gpu_core:
        return None
    sub = SubgraphView(state, list(wcc))
    anc = _reachable(gpu_core, sub.predecessors)
    desc = _reachable(gpu_core, sub.successors)
    # Any CPU node both after one GPU node and before another is a GPU -> CPU -> GPU interleaving
    if any(kinds[n] == NodeKind.CPU for n in anc & desc):
        return None

    gpu_set = _close_scope_exits(
        state, {n for n in wcc if kinds[n] == NodeKind.GPU or (kinds[n] == NodeKind.NEUTRAL and n in anc and n in desc)}
    )
    before_set = _close_scope_exits(state, {n for n in wcc if kinds[n] == NodeKind.CPU and n not in desc})
    suffix_set = _close_scope_exits(state, {n for n in wcc if kinds[n] == NodeKind.CPU and n in desc})
    if not (before_set or suffix_set):
        return None
    return (
        [n for n in wcc if n in before_set],
        [n for n in wcc if n in gpu_set],
        [n for n in wcc if n in suffix_set],
    )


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
        before, gpu = OrderedSet(), OrderedSet()
        has_suffix = False
        for wcc in weakly_connected_node_sets(state):
            kind = fold_kinds(classify_node(n, sdfg, state) for n in wcc)
            if kind == NodeKind.MIXED:
                # A mixed component that does not decompose as [CPU?, GPU, CPU?] refuses the state.
                chain = chain_bands(wcc, sdfg, state)
                if chain is None:
                    return False
                before.update(chain[0])
                gpu.update(chain[1])
                has_suffix = has_suffix or bool(chain[2])
            elif kind == NodeKind.CPU:
                before.update(wcc)
            elif kind == NodeKind.GPU:
                gpu.update(wcc)
            # A NEUTRAL component (access nodes only) stays in the state
        if not gpu or not (before or has_suffix):
            return False
        lift(state, before, f"{state.label}_cpu_before")
        if has_suffix:
            lift(state, gpu, f"{state.label}_gpu_middle")
        return True
