# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Which control flow a block is under: a specialization's sequential arm, or a path that always runs."""

from dace.sdfg import SDFG
from dace.sdfg.state import BreakBlock, ConditionalBlock, ContinueBlock, ControlFlowRegion, LoopRegion, ReturnBlock
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.offloading.host_maps import holds_fallback_loop


def in_sequential_specialization_arm(block) -> bool:
    """Whether ``block`` is inside the sequential arm of a guarded specialization.

    A fallback LoopRegion pinned by ``pinned_by`` is host code owning its own copies; only a top-level
    loop marker counts, not any loop under a conditional.
    """
    current = block
    while current is not None:
        # A branch owns the arm when its top level holds the pinned fallback loop; copy states sit beside it.
        if (
            isinstance(current, ControlFlowRegion)
            and isinstance(current.parent_graph, ConditionalBlock)
            and holds_fallback_loop(current)
        ):
            return True
        current = current.parent_graph
    return False


def runs_on_every_path(block) -> bool:
    """Whether ``block`` runs on every path through its SDFG: no conditional around it, only loops that provably
    iterate, and no conditional edge, break, continue or return on the way."""
    region = block.parent_graph
    while True:
        if not isinstance(region, SDFG) and (
            not isinstance(region, LoopRegion) or not loop_analysis.loop_provably_at_least_one_iteration(region)
        ):
            return False
        if any(not edge.data.is_unconditional() for edge in region.edges()):
            return False
        if any(isinstance(b, (BreakBlock, ContinueBlock, ReturnBlock)) for b in region.all_control_flow_blocks()):
            return False
        if isinstance(region, SDFG):
            return True
        region = region.parent_graph


def runs_in_every_version(block) -> bool:
    """:func:`runs_on_every_path`, or at the top level of the parallel arm of a guarded specialization that does: its
    other arm runs the same loop in order, so no guard of the program decides whether ``block`` runs."""
    arm = block.parent_graph
    conditional = arm.parent_graph if arm is not None else None
    if not isinstance(conditional, ConditionalBlock):
        return runs_on_every_path(block)
    others = [branch for condition, branch in conditional.branches if branch is not arm]
    return (
        len(others) == 1
        and holds_fallback_loop(others[0])
        and not holds_fallback_loop(arm)
        and all(edge.data.is_unconditional() for edge in arm.edges())
        and runs_on_every_path(conditional)
    )
