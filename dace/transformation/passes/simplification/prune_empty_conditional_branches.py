# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later

from dace import properties
from dace.frontend.python import astutils
from dace.sdfg.sdfg import InterstateEdge
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation


@properties.make_properties
@transformation.explicit_cf_compatible
class PruneEmptyConditionalBranches(ppl.ControlFlowRegionPass):
    """
    Prunes empty (or no-op) conditional branches from conditional blocks.
    """

    CATEGORY: str = "Simplification"

    def __init__(self):
        super().__init__()
        self.apply_to_conditionals = True

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified & ppl.Modifies.CFG

    def apply(self, region: ControlFlowRegion, _) -> int | None:
        if not isinstance(region, ConditionalBlock):
            return None
        removed_branches = 0
        behind = 0  # How many of the branches that stay follow
        for index in range(len(region.branches) - 1, -1, -1):
            cond, branch = region.branches[index]
            blocks = branch.nodes()
            empty = len(blocks) == 0 or (
                len(blocks) == 1 and isinstance(blocks[0], SDFGState) and len(blocks[0].nodes()) == 0
            )
            # The branches behind run only if this condition fails. One of them can say so itself, for several an empty
            # branch is shorter than the condition once more in each.
            if not empty or behind > 1:
                behind += 1
                continue
            if behind == 1:
                next_cond, next_branch = region.branches[index + 1]
                fails = astutils.negate_expr(cond.code[0])
                if next_cond is not None:
                    fails = astutils.and_expr(fails, next_cond.code[0])
                region._branches[index + 1] = (properties.CodeBlock([fails]), next_branch)
            region.remove_branch(branch)
            removed_branches += 1

        if len(region.branches) == 0:
            # The conditional has become entirely empty, remove it.
            replacement_node_before = region.parent_graph.add_state_before(region)
            replacement_node_after = region.parent_graph.add_state_after(region)
            region.parent_graph.add_edge(replacement_node_before, replacement_node_after, InterstateEdge())
            region.parent_graph.remove_node(region)

        if removed_branches > 0:
            return removed_branches
        return None
