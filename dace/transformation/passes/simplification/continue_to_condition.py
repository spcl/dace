# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import copy
from typing import Any

import sympy

from dace import properties
from dace import sdfg as sd
from dace.sdfg.sdfg import SDFG
from dace.sdfg.state import ConditionalBlock, ContinueBlock, ControlFlowRegion, LoopRegion, SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.interstate import move_loop_invariant_if_up
from dace.transformation.passes.analysis import loop_analysis


def ends_loop_body(region: ControlFlowRegion) -> bool:
    """Whether ``region`` is a loop body, or ends one: every block enclosing it up to the loop is the last of its own
    region, so a ``continue`` in ``region`` skips only what follows it there."""
    while not isinstance(region, LoopRegion):
        if isinstance(region, SDFG):
            return False
        block = region.parent_graph if isinstance(region.parent_graph, ConditionalBlock) else region
        region = block.parent_graph
        if region is None or region.out_degree(block) != 0:
            return False
    return True


def continue_condition(block: ConditionalBlock) -> str | None:
    """When every path through ``block`` only continues (``if a: continue`` / ``elif b: continue``, the ``elif`` nested
    in an else branch as the frontend builds it), the condition under which it continues; otherwise ``None``."""
    parts = []
    for cond, branch in block.branches:
        nodes = branch.nodes()
        if len(nodes) != 1:
            return None
        if cond is not None and isinstance(nodes[0], ContinueBlock):
            parts.append(f"({cond.as_string})")
        elif cond is None and isinstance(nodes[0], ConditionalBlock):
            inner = continue_condition(nodes[0])
            if inner is None:
                return None
            parts.append(f"({inner})")
        else:
            return None
    return " or ".join(parts)


def merge_continue_chains(sdfg: SDFG) -> None:
    """Rewrite each chain of continues as one ``if <union>: continue``, the form the conversion below matches."""
    for block, _ in list(sdfg.all_nodes_recursive()):
        if not isinstance(block, ConditionalBlock) or len(block.branches) < 2:
            continue
        union = continue_condition(block)
        if union is None or block.branches[0][0] is None:
            continue
        for _, branch in block.branches[1:]:
            block.remove_branch(branch)
        block.branches[0][0].as_string = union


def drop_zero_trip_guard(guard: ConditionalBlock) -> None:
    """Splice out ``guard`` when it holds only a loop that runs exactly when the guard does: ``if jend < jstart:
    continue`` before ``for j in range(jstart, jend + 1)`` (qe_vexx_k). Kept, the guard is copied onto every block of
    the loop body, and a buffer written under it and read outside it is no longer private to an iteration."""
    from dace.transformation.interstate.move_loop_invariant_if_up import splice_guard  # avoid an import cycle

    region = guard.parent_graph
    if region is None or guard not in region.nodes() or len(guard.branches) != 1:
        return
    cond, body = guard.branches[0]
    loops = [b for b in body.nodes() if isinstance(b, LoopRegion)]
    others = [b for b in body.nodes() if not isinstance(b, LoopRegion)]
    if len(loops) != 1 or any(not isinstance(b, SDFGState) or not b.is_empty() for b in others):
        return
    if any(e.data.assignments or not e.data.is_unconditional() for e in body.edges()):
        return
    loop = loops[0]
    start, end = loop_analysis.get_init_assignment(loop), loop_analysis.get_loop_end(loop)
    step = loop_analysis.get_loop_stride(loop)
    if start is None or end is None or step is None or not (sympy.sympify(step).is_number and step > 0):
        return
    if move_loop_invariant_if_up.guards_equal(cond.as_string, f"not (({end}) < ({start}))"):
        splice_guard(region, guard, take=True)


@properties.make_properties
@transformation.explicit_cf_compatible
class ContinueToCondition(ppl.Pass):
    """
    Converts all continue statements in a loop to a condition in the loop.
    """

    CATEGORY: str = "Simplification"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified & ppl.Modifies.CFG

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Turn every eligible ``continue`` into a guard on the rest of the loop body.

        :param sdfg: The SDFG to transform in place.
        :param pipeline_results: Results of prior passes in the pipeline (unused).
        :returns: Number of continue blocks converted, or ``None`` if there were none.
        """
        merge_continue_chains(sdfg)
        converted = 0
        # Materialised before the first apply: applying REMOVES the conditional block and the
        # states after it from their region, so a generator over the live graph hands back nodes
        # that no longer belong to it. ``can_be_applied`` re-checks each candidate for exactly that.
        guards = []
        for node, _ in list(sdfg.all_nodes_recursive()):
            if self.can_be_applied(node):
                guards.append(node.parent_graph.parent_graph)
                self.apply(node, sdfg)
                converted += 1
        for guard in guards:
            drop_zero_trip_guard(guard)

        return converted or None

    def can_be_applied(self, cb: ContinueBlock) -> bool:
        # Must be a continue block...
        if not isinstance(cb, ContinueBlock):
            return False

        # ...in a conditional block...
        pg = cb.parent_graph.parent_graph
        if not isinstance(pg, ConditionalBlock):
            return False
        if len(pg.branches) != 1:
            return False

        # ...with a single branch...
        code, cfg = pg.branches[0]
        if len(cfg.nodes()) != 1:
            return False
        if cfg.nodes()[0] is not cb:
            return False

        # ...and the parent graph must have a single successor..
        outer_cfg = pg.parent_graph
        # A previous apply in this same pass can have detached ``pg`` from it -- ``parent_graph``
        # still names the old region, but the region no longer holds the node, and ``successors``
        # raises ``KeyError`` on it rather than answering zero (subset_sum, four nested continues).
        if outer_cfg is None or pg not in outer_cfg.nodes():
            return False
        if len(outer_cfg.successors(pg)) > 1:
            return False

        # ..and nothing of the loop body may run after the region holding it.
        return ends_loop_body(outer_cfg)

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

        # ``cfg.add_node`` re-homed each copy, nested SDFGs included; the removals unlist the originals.
        for node in to_remove:
            outer_cfg.remove_node(node)
