# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Removal of loops that do nothing."""

from typing import Any

from dace import SDFG, InterstateEdge, properties, symbolic
from dace.sdfg.state import BreakBlock, ControlFlowBlock, ControlFlowRegion, LoopRegion, ReturnBlock
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.unique_loop_iterators import exit_value, symbol_readers


def counter_read_outside(loop: LoopRegion, readers: dict[str, set[ControlFlowBlock]]) -> bool:
    """Whether a block of ``readers`` outside ``loop`` reads its counter. A loop with a counter of that name around the
    block binds the name itself."""
    name = loop.loop_variable
    for block in readers.get(name, ()):
        region = block
        while region is not None and not (isinstance(region, LoopRegion) and region.loop_variable == name):
            region = region.parent_graph
        if region is None:
            return True
    return False


def value_left(loop: LoopRegion) -> Any | None:
    """What the empty ``loop`` leaves in its counter, or ``None`` if that is unknown."""
    if loop.inverted:
        return None
    if isinstance(loop.start_block, BreakBlock):
        return loop_analysis.get_init_assignment(loop)
    return exit_value(loop)


@properties.make_properties
@transformation.explicit_cf_compatible
class EmptyLoopElimination(ppl.Pass):
    """
    Removes all loops with empty bodies. A counter that is read outside its loop is assigned the value the loop leaves
    in it; the loop stays if that value is unknown.
    """

    CATEGORY: str = "Simplification"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        # If connectivity or any edges were changed, some more loops might be dead
        return modified & ppl.Modifies.CFG

    def apply_pass(self, sdfg: SDFG, _) -> int | None:
        loops = [
            (n, parent)
            for n, parent in sdfg.all_nodes_recursive()
            if isinstance(n, LoopRegion) and parent.in_degree(n) <= 1 and parent.out_degree(n) <= 1
        ]

        readers = symbol_readers(sdfg, {n.loop_variable for n, _ in loops if n.loop_variable})
        changed = True
        num_removed = 0
        while changed:
            changed = False
            # Ordered, not a set: removal can splice in a new state whose label is uniquified, so
            # the order decides which loop's replacement keeps the base name. Tuples of graph
            # objects hash by id(), so a set would order that by allocation history. ``loops`` is
            # already unique, so a list loses nothing.
            cfgs_to_rm: list[tuple[LoopRegion, ControlFlowRegion]] = []

            for node, parent in loops:
                inner_nodes = node.nodes()
                if (
                    len(inner_nodes) == 1
                    and len(inner_nodes[0].nodes()) == 0
                    and not isinstance(inner_nodes[0], ReturnBlock)
                ):
                    cfgs_to_rm.append((node, parent))

            for node, parent_graph in cfgs_to_rm:
                if node.loop_variable and counter_read_outside(node, readers):
                    value = value_left(node)
                    if value is None:
                        loops.remove((node, parent_graph))
                        continue
                    text = symbolic.symstr(value, arrayexprs=frozenset(node.sdfg.arrays))
                    parent_graph.add_state_after(node, assignments={node.loop_variable: f"({text})"})
                self._remove_node_connect_src_and_dst(node, parent_graph)
                num_removed += 1
                loops.remove((node, parent_graph))
                changed = True

        if num_removed > 0:
            return num_removed
        return None

    def _remove_node_connect_src_and_dst(self, node: LoopRegion, parent_graph: ControlFlowRegion):
        ies = parent_graph.in_edges(node)
        oes = parent_graph.out_edges(node)
        assert len(ies) <= 1 and len(oes) <= 1

        if len(ies) == 0 and len(oes) == 0:
            parent_graph.add_state_before(node)
            parent_graph.remove_node(node)
            return

        if len(ies) == 0:
            parent_graph.add_state_before(node)
        if len(oes) == 0:
            parent_graph.add_state_after(node)

        ies = parent_graph.in_edges(node)
        oes = parent_graph.out_edges(node)
        before, after = ies[0].data, oes[0].data
        # One edge assigns all at once: an assignment or test after the loop reading what the edge before sets, or a
        # test on either side, keeps both edges around an empty state
        if (
            before.is_unconditional()
            and after.is_unconditional()
            and not after.read_symbols() & before.assignments.keys()
        ):
            new_assignments = dict()
            new_assignments.update(before.assignments)
            new_assignments.update(after.assignments)
            parent_graph.add_edge(ies[0].src, oes[0].dst, InterstateEdge(condition="1", assignments=new_assignments))
        else:
            empty = parent_graph.add_state(f"{node.label}_empty")
            parent_graph.add_edge(ies[0].src, empty, before)
            parent_graph.add_edge(empty, oes[0].dst, after)
        parent_graph.remove_node(node)
