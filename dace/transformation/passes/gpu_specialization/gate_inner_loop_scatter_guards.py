# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Gate scatter-conflict guards inside sequential loops behind a minimum-length threshold.

When a dispatch-mode scatter guard sits inside a sequential ``LoopRegion`` whose fallback branch
already contains a parallel ``Map`` (such as ICON ``zekin_gather_scatter``: ``for jb: map jk:
for jc:``), checking a tiny inner scatter on every outer iteration both pays per-iteration guard
overhead (including ``gpuStreamSynchronize`` on GPU) and blocks outer-loop-into-lane-map
interchange on CPU.

When the checked element count is invariant with respect to the sequential loop and the fallback
branch already has parallel maps, this pass versions the enclosing loop on
``length_expr >= min_elements``: large inner scatters keep the guarded loop, while small ones run
the unguarded fallback loop directly (restoring lane-map interchange on CPU and eliminating
per-iteration syncs on GPU).
"""

import copy
from typing import Any

from ordered_set import OrderedSet

from dace import properties, symbolic
from dace.libraries.sort.nodes.scatter_conflict_check import ScatterConflictCheck
from dace.properties import CodeBlock
from dace.sdfg import SDFG, nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation as xf
from dace.transformation.passes.loop_specialization import version_block
from dace.transformation.passes.parallelization.contracts.guarded_scatter import privatize_clone_local_transients

#: Minimum checked elements before paying per-iteration inner-loop scatter guards.
INNER_SCATTER_GUARD_MIN_ELEMENTS = 1024


def conflict_check_length(state: SDFGState, check_node: ScatterConflictCheck) -> symbolic.SymbolicType | None:
    """Element count checked by ``check_node`` from its input memlet subset."""
    for edge in state.in_edges(check_node):
        if edge.dst_conn == ScatterConflictCheck.INPUT_CONNECTOR_NAME and edge.data.subset is not None:
            return symbolic.simplify(edge.data.subset.num_elements())
    return None


def conflict_results(state: SDFGState, check_node: ScatterConflictCheck) -> OrderedSet[str]:
    """The containers holding what ``check_node`` computed: its outputs and the copies made of them in ``state``."""
    found: OrderedSet[str] = OrderedSet()
    pending = [edge.dst for edge in state.out_edges(check_node) if isinstance(edge.dst, nodes.AccessNode)]
    while pending:
        node = pending.pop()
        found.add(node.data)
        pending.extend(edge.dst for edge in state.out_edges(node) if isinstance(edge.dst, nodes.AccessNode))
    return found


def state_only_serves_conflict_check(sdfg: SDFG, check_state: SDFGState, check_node: ScatterConflictCheck) -> bool:
    """True iff every write in ``check_state`` targets only guard-private transients consumed by ``check_node``."""
    check_inputs = {
        edge.src.data for edge in check_state.in_edges(check_node) if isinstance(edge.src, nodes.AccessNode)
    }
    allowed_writes = conflict_results(check_state, check_node) | {
        name for name in check_inputs if name.startswith("_scatter_joint_key_")
    }
    for node in check_state.nodes():
        if isinstance(node, nodes.AccessNode) and check_state.in_degree(node) > 0:
            desc = sdfg.arrays.get(node.data)
            if desc is None or not desc.transient or node.data not in allowed_writes:
                return False
        elif isinstance(node, nodes.NestedSDFG):
            return False
        elif isinstance(node, nodes.LibraryNode) and node is not check_node:
            return False
    return True


def branch_has_parallel_map(branch: ControlFlowRegion) -> bool:
    """Whether ``branch`` already contains at least one parallel ``MapEntry``."""
    return any(isinstance(node, nodes.MapEntry) for node, state in branch.all_nodes_recursive())


def already_profitability_gated(region: LoopRegion) -> bool:
    """True if ``region`` already sits inside a profitability branch emitted by this pass."""
    parent = region.parent_graph
    return isinstance(parent, ControlFlowRegion) and parent.label.endswith("_scatter_guarded")


def match_hoistable_guarded_loop(
    region: LoopRegion,
) -> tuple[ConditionalBlock, symbolic.SymbolicType] | None:
    """Match a sequential ``LoopRegion`` whose sole body is a dispatch-mode scatter guard with parallel fallback."""
    if not region.loop_variable or region.parent_graph is None or already_profitability_gated(region):
        return None

    check_states = [
        block
        for block in region.nodes()
        if isinstance(block, SDFGState) and any(isinstance(node, ScatterConflictCheck) for node in block.nodes())
    ]
    if len(check_states) != 1:
        return None
    check_state = check_states[0]
    checks = [node for node in check_state.nodes() if isinstance(node, ScatterConflictCheck)]
    if len(checks) != 1:
        return None
    check_node = checks[0]
    if not state_only_serves_conflict_check(region.sdfg, check_state, check_node):
        return None

    length_expr = conflict_check_length(check_state, check_node)
    if length_expr is None:
        return None
    if region.loop_variable in {str(sym) for sym in length_expr.free_symbols}:
        return None

    out_edges = list(region.out_edges(check_state))
    if len(out_edges) != 1:
        return None
    out_edge = out_edges[0]
    dispatcher = out_edge.dst
    if not isinstance(dispatcher, ConditionalBlock) or region.in_degree(dispatcher) != 1:
        return None
    if region.out_degree(dispatcher) != 0:
        return None
    if not out_edge.data.is_unconditional() or out_edge.data.assignments:
        return None
    if len(dispatcher.branches) != 2:
        return None

    branch_cond, seq_branch = dispatcher.branches[0]
    else_cond, par_branch = dispatcher.branches[1]
    del par_branch
    if branch_cond is None or else_cond is not None or not branch_has_parallel_map(seq_branch):
        return None

    # A guard is data: the dispatcher reads the scalar the check's count is copied into
    if not conflict_results(check_state, check_node) & branch_cond.get_free_symbols():
        return None

    expected_blocks = {check_state, dispatcher}
    in_edges = list(region.in_edges(check_state))
    if len(in_edges) == 1:
        in_edge = in_edges[0]
        candidate = in_edge.src
        if (
            isinstance(candidate, SDFGState)
            and candidate.label.startswith("_scatter_joint_key_fill_")
            and region.in_degree(candidate) == 0
            and region.out_degree(candidate) == 1
            and in_edge.data.is_unconditional()
            and not in_edge.data.assignments
        ):
            expected_blocks.add(candidate)
        else:
            return None
    elif in_edges:
        return None

    if set(region.nodes()) != expected_blocks:
        return None
    return dispatcher, length_expr


def build_unguarded_loop_clone(region: LoopRegion, seq_branch: ControlFlowRegion) -> LoopRegion:
    """Create a ``LoopRegion`` with ``region``'s header and a deep copy of ``seq_branch`` as its body."""
    unguarded = LoopRegion(
        label=f"{region.label}_unguarded",
        condition_expr=copy.deepcopy(region.loop_condition),
        loop_var=region.loop_variable,
        initialize_expr=copy.deepcopy(region.init_statement),
        update_expr=copy.deepcopy(region.update_statement),
        inverted=region.inverted,
        sdfg=region.sdfg,
    )
    cloned_branch = copy.deepcopy(seq_branch)
    cloned_blocks = list(cloned_branch.nodes())
    cloned_edges = [(edge.src, edge.dst, copy.deepcopy(edge.data)) for edge in cloned_branch.edges()]
    start_block = cloned_branch.start_block

    for block in cloned_blocks:
        cloned_branch.remove_node(block)
        if isinstance(block, SDFGState):
            for node in block.nodes():
                if isinstance(node, nodes.NestedSDFG):
                    node.sdfg.parent_sdfg = region.sdfg
        unguarded.add_node(block, is_start_block=(block is start_block), ensure_unique_name=True)
    for src, dst, edge_data in cloned_edges:
        unguarded.add_edge(src, dst, edge_data)
    return unguarded


@properties.make_properties
@xf.explicit_cf_compatible
class GateInnerLoopScatterGuards(ppl.Pass):
    """Version a sequential loop holding an inner scatter guard on ``length_expr >= min_elements``."""

    CATEGORY: str = "Optimization Preparation"

    min_elements = properties.Property(
        dtype=int,
        default=INNER_SCATTER_GUARD_MIN_ELEMENTS,
        desc="Minimum checked element count required to execute a per-iteration scatter guard inside a sequential loop.",
    )

    def __init__(self, min_elements: int = INNER_SCATTER_GUARD_MIN_ELEMENTS):
        super().__init__()
        self.min_elements = min_elements

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        del modified
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        del pipeline_results
        gated = 0
        for sd in list(sdfg.all_sdfgs_recursive()):
            for region in list(sd.all_control_flow_regions()):
                if not isinstance(region, LoopRegion):
                    continue
                if region.parent_graph is None or region not in region.parent_graph.nodes():
                    continue
                matched = match_hoistable_guarded_loop(region)
                if matched is None:
                    continue
                dispatcher, length_expr = matched
                seq_branch = dispatcher.branches[0][1]
                unguarded_loop = build_unguarded_loop_clone(region, seq_branch)
                condition = CodeBlock(f"({symbolic.symstr(length_expr)}) >= {self.min_elements}")
                version_block(
                    region,
                    label=f"_scatter_guard_profitability_{region.label}",
                    first=(condition, region, f"{region.label}_scatter_guarded"),
                    second=(None, unguarded_loop, f"{region.label}_scatter_unguarded"),
                )
                # Both arms hold the parallel maps: a transient named in two arms is shared by the threads of a map
                privatize_clone_local_transients(sd, region, unguarded_loop)
                gated += 1
        return gated or None
