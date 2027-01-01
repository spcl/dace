# Copyright 2019-2025 ETH Zurich and the DaCe authors. All rights reserved.
import copy
from typing import Any

from dace import properties
from dace import sdfg as sd
from dace.sdfg import utils as sdutil
from dace.sdfg.sdfg import SDFG
from dace.sdfg.state import ConditionalBlock, ContinueBlock, LoopRegion
from dace.transformation import pass_pipeline as ppl
from dace.transformation.refusal import Refusal


@properties.make_properties
class ContinueToCondition(ppl.Pass):
    """
    Converts all continue statements in a loop to a condition in the loop.
    """

    CATEGORY: str = "Simplification"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified & ppl.Modifies.CFG

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> Any | None:
        for node, parent in sdfg.all_nodes_recursive():
            if self.can_be_applied(node):
                self.apply(node, sdfg)

    def can_be_applied(self, cb: ContinueBlock) -> bool | Refusal:
        # Must be a continue block...
        if not isinstance(cb, ContinueBlock):
            return Refusal("The block is not a continue block", cb)

        # ...in a conditional block...
        pg = cb.parent_graph.parent_graph
        if not isinstance(pg, ConditionalBlock):
            return Refusal("The continue block is not directly in a branch of a conditional block", cb)
        if len(pg.branches) != 1:
            return Refusal("The conditional block around the continue block does not have exactly one branch", pg)

        # ...with a single branch...
        code, cfg = pg.branches[0]
        if len(cfg.nodes()) != 1:
            return Refusal("The branch contains other blocks than the continue block", cfg)
        if cfg.nodes()[0] is not cb:
            return Refusal("The only block of the branch is not the continue block", cfg)

        # ...and the parent graph must have a single successor..
        outer_cfg = pg.parent_graph
        if len(outer_cfg.successors(pg)) > 1:
            return Refusal("The conditional block has more than one successor", pg)

        # ..and the conditional block must be directly nested in a loop.
        if not isinstance(outer_cfg, LoopRegion):
            return Refusal("The conditional block is not directly in a loop", pg)

        return True

    def apply(self, cb: ContinueBlock, sdfg: sd.SDFG):
        # If there are no successors, we can just remove the continue node
        pg: ConditionalBlock = cb.parent_graph.parent_graph
        outer_cfg = pg.parent_graph
        if len(outer_cfg.successors(pg)) == 0:
            outer_cfg.add_state_after(pg)  # Replacement
            outer_cfg.remove_node(pg)
            return

        # Eliminate the continue node
        cfg = pg.branches[0][1]
        cfg.remove_node(cb)

        # Flip the condition
        pg.branches[0][0].as_string = f"not({pg.branches[0][0].as_string})"

        # Insert all the nodes after the conditional block into the conditional block
        state_name = sdfg._find_new_name("c2c_init")
        to_process = list(outer_cfg.successors(pg))
        old_new_mapping = {pg: cfg.add_state(state_name)}
        to_remove = []
        while to_process:
            node = to_process.pop(0)
            to_process.extend(outer_cfg.successors(node))
            new_node = copy.deepcopy(node)
            old_new_mapping[node] = new_node
            cfg.add_node(new_node)

            for edge in outer_cfg.in_edges(node):
                cfg.add_edge(
                    old_new_mapping[edge.src],
                    new_node,
                    copy.deepcopy(edge.data),
                )
            to_remove.append(node)

        for node in to_remove:
            outer_cfg.remove_node(node)

        # Fix sdfg parents
        sdutil.set_nested_sdfg_parent_references(sdfg)
