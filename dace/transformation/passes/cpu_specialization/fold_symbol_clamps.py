# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fold a clamp of an interstate symbol into the assignment it clamps.

``x = e`` on the edge into ``if e > c: x = c`` (no else, no dataflow in the branch) is ``x = min(e, c)``; ``e < c`` is
``max``. The symbol then has one definition, which the range-privatized scatter needs of its index: the clamped bin
of a histogram (``hist[min(img[i, j], nbins - 1)] += 1``) has two otherwise.
"""

from typing import Any

import sympy

from dace import SDFG, symbolic
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, SDFGState
from dace.transformation import pass_pipeline as ppl

#: The clamp a relation ``value op bound`` makes when its branch assigns ``bound``.
CLAMPS = {sympy.StrictGreaterThan: "min", sympy.GreaterThan: "min", sympy.StrictLessThan: "max", sympy.LessThan: "max"}
#: The same relation written ``bound op value``.
MIRRORED = {
    sympy.StrictLessThan: "min",
    sympy.LessThan: "min",
    sympy.StrictGreaterThan: "max",
    sympy.GreaterThan: "max",
}


def clamp_of(region: ControlFlowRegion, block: ConditionalBlock) -> tuple[Any, str, str] | None:
    """``(edge into block, symbol, folded value)`` when ``block`` clamps the symbol that edge assigns, else ``None``."""
    if len(block.branches) != 1 or block.branches[0][0] is None:
        return None
    condition, branch = block.branches[0]
    if not all(isinstance(n, SDFGState) and not n.nodes() for n in branch.nodes()):
        return None
    if not all(e.data.is_unconditional() for e in branch.edges()):
        return None
    assigned = [(k, v) for e in branch.edges() for k, v in e.data.assignments.items()]
    entering = region.in_edges(block)
    if len(assigned) != 1 or len(entering) != 1 or not entering[0].data.is_unconditional():
        return None
    name, bound = assigned[0]
    if name not in entering[0].data.assignments:
        return None
    value = entering[0].data.assignments[name]
    try:
        relation = symbolic.pystr_to_symbolic(condition.as_string)
        value_expr, bound_expr = symbolic.pystr_to_symbolic(value), symbolic.pystr_to_symbolic(bound)
    except (TypeError, ValueError, SyntaxError):
        return None
    kind = type(relation)
    if (
        kind in CLAMPS
        and symbolic.provably_equal(relation.lhs, value_expr)
        and symbolic.provably_equal(relation.rhs, bound_expr)
    ):
        return entering[0], name, f"{CLAMPS[kind]}({value}, {bound})"
    if (
        kind in MIRRORED
        and symbolic.provably_equal(relation.lhs, bound_expr)
        and symbolic.provably_equal(relation.rhs, value_expr)
    ):
        return entering[0], name, f"{MIRRORED[kind]}({value}, {bound})"
    return None


class FoldSymbolClamps(ppl.Pass):
    """Fold every ``x = e; if e > c: x = c`` (or ``<``) into ``x = min(e, c)`` (or ``max``)."""

    CATEGORY: str = "Simplification"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.InterstateEdges

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified & ppl.Modifies.CFG

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: The number of clamps folded, or ``None`` if none was."""
        folded = 0
        for region in list(sdfg.all_control_flow_regions(recursive=True)):
            for block in list(region.nodes()):
                if not isinstance(block, ConditionalBlock):
                    continue
                found = clamp_of(region, block)
                if found is None:
                    continue
                edge, name, value = found
                edge.data.assignments[name] = value
                # an empty state takes the conditional's place and edges
                stand_in = region.add_state(f"{block.label}_folded")
                for e in region.in_edges(block):
                    region.add_edge(e.src, stand_in, e.data)
                for e in region.out_edges(block):
                    region.add_edge(stand_in, e.dst, e.data)
                region.remove_node(block)
                folded += 1
        if folded:
            sdfg.reset_cfg_list()
        return folded or None
