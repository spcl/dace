# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Fold assignment-only conditionals into one assignment and hoist straight-line assignments to the SDFG's start.

A symbol is the IR's statement that a value is fixed for what follows; the earlier it is fixed, the fewer states and
conditionals stand between the maps that use it. Two rewrites move every symbol assignment that can move as far up as
it goes:

* A conditional block whose every branch only assigns symbols (a chain of empty states) is one assignment of
  conditional expressions: ``if c: l = True else: l = False`` becomes ``l = (True if c else False)``, and ICON's
  ``get_indices`` (``if jb == startblk: s = max(1, s_in); e = nproma; if jb == endblk: e = e_in``) folds inner block
  first into ``e = (e_in if jb == endblk else nproma)``. A symbol a branch leaves alone keeps the value the edge into
  the conditional assigned it; without such an edge the block stays.
* An assignment on the straight-line prefix of an SDFG's top-level region (every edge there runs on every execution)
  moves to one head edge at the start when its symbol has no other assignment, nothing before it reads the symbol, and
  what it reads is a free symbol, an earlier hoisted one, or data nothing before it writes.

Edges whose assignments read another symbol the same edge assigns are left alone: their meaning would depend on the
order the assignments run in.
"""

import ast
from typing import Any

from dace import SDFG, InterstateEdge, properties
from dace.frontend.python import astutils
from dace.ordered import OrderedSet
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, ControlFlowRegion, LoopRegion, SDFGState, is_written
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.canonicalize.cascade_iedge_assignments_up import names_read_by


def substitute(expr: str, env: dict[str, str]) -> str:
    """``expr`` with every symbol ``env`` names replaced by its parenthesized value."""
    if not env:
        return expr
    tree = astutils.ASTFindReplace({key: f"({value})" for key, value in env.items()}).visit(
        ast.parse(expr.strip(), mode="eval")
    )
    return ast.unparse(tree)


def order_free(assignments: dict[str, str]) -> bool:
    """Whether no value reads a symbol another assignment of the same edge writes, so their order does not matter."""
    return all(not (names_read_by(value) & (assignments.keys() - {key})) for key, value in assignments.items())


def branch_assignments(region: ControlFlowRegion) -> dict[str, str] | None:
    """The assignments a branch makes, composed in order, when it is a chain of empty states joined by unconditional
    edges; ``None`` for any other branch."""
    if any(not isinstance(b, SDFGState) or b.number_of_nodes() > 0 for b in region.nodes()):
        return None
    env: dict[str, str] = {}
    block, visited = region.start_block, 1
    while region.out_degree(block) > 0:
        edges = region.out_edges(block)
        if len(edges) != 1 or not edges[0].data.is_unconditional():
            return None
        assignments = {key: str(value) for key, value in edges[0].data.assignments.items()}
        if not order_free(assignments):
            return None
        env.update({key: substitute(value, env) for key, value in assignments.items()})
        block, visited = edges[0].dst, visited + 1
    return env if visited == region.number_of_nodes() else None


def fold_conditional(parent: ControlFlowRegion, block: ConditionalBlock) -> bool:
    """Replace ``block`` by one edge of conditional-expression assignments; whether it did."""
    arms = []
    for condition, region in block.branches:
        env = branch_assignments(region)
        if env is None:
            return False
        arms.append((condition, env))
    keys = list(OrderedSet(key for condition, env in arms for key in env))
    if not keys:
        return False
    has_else = arms[-1][0] is None
    # A symbol some path leaves alone keeps the value every edge into the block assigns it
    incoming = parent.in_edges(block)
    for key in keys:
        if has_else and all(key in env for condition, env in arms):
            continue
        if not incoming or any(key not in e.data.assignments for e in incoming):
            return False
    folded: dict[str, str] = {}
    for key in keys:
        value = arms[-1][1].get(key, key) if has_else else key
        for condition, env in reversed(arms[:-1] if has_else else arms):
            value = f"(({env.get(key, key)}) if ({condition.as_string}) else ({value}))"
        folded[key] = value
    if not order_free({key: value for key, value in folded.items() if value != key}):
        return False
    head = parent.add_state(f"{block.label}_folded", is_start_block=parent.start_block is block)
    tail = parent.add_state(f"{block.label}_folded_end")
    parent.add_edge(head, tail, InterstateEdge(assignments=folded))
    for e in parent.in_edges(block):
        parent.add_edge(e.src, head, e.data)
    for e in parent.out_edges(block):
        parent.add_edge(tail, e.dst, e.data)
    parent.remove_node(block)
    return True


def data_written(block: ControlFlowBlock) -> OrderedSet[str]:
    """Every container an access node inside ``block`` writes."""
    states = [block] if isinstance(block, SDFGState) else list(block.states())
    return OrderedSet(
        n.data for st in states for n in st.nodes() if isinstance(n, nodes.AccessNode) and is_written(st, n)
    )


def fold_all(sdfg: SDFG) -> int:
    """Fold every assignment-only conditional of ``sdfg`` (not its nested SDFGs), innermost first."""
    folded = 0
    changed = True
    while changed:
        changed = False
        for block in list(sdfg.all_control_flow_blocks()):
            if isinstance(block, ConditionalBlock) and block.parent_graph is not None:
                if block in block.parent_graph.nodes() and fold_conditional(block.parent_graph, block):
                    folded += 1
                    changed = True
    return folded


def hoist_to_head(sdfg: SDFG) -> int:
    """Move the assignments of ``sdfg``'s straight-line prefix that may run first onto one head edge."""
    defined: dict[str, int] = {}
    for e in sdfg.all_interstate_edges():
        for key in e.data.assignments:
            defined[key] = defined.get(key, 0) + 1
    for region in sdfg.all_control_flow_regions():
        if isinstance(region, LoopRegion) and region.loop_variable:
            defined[str(region.loop_variable)] = 2
    head: dict[str, str] = {}
    written: OrderedSet[str] = OrderedSet()
    read: OrderedSet[str] = OrderedSet()
    block, seen = sdfg.start_block, {sdfg.start_block}
    while sdfg.out_degree(block) == 1 and sdfg.out_edges(block)[0].data.is_unconditional():
        read.update(str(symbol) for symbol in block.free_symbols)
        written.update(data_written(block))
        edge = sdfg.out_edges(block)[0]
        assignments = {key: str(value) for key, value in edge.data.assignments.items()}
        if order_free(assignments):
            for key, value in assignments.items():
                names = names_read_by(value)
                movable = (
                    defined.get(key) == 1
                    and key not in read
                    and key not in sdfg.arrays
                    and all(n in head or (n not in defined and n not in written) for n in names)
                )
                if movable:
                    head[key] = value
                    del edge.data.assignments[key]
        read.update(edge.data.read_symbols())
        block = edge.dst
        if block in seen:
            break
        seen.add(block)
    if not head:
        return 0
    # One edge per dependency level: DaCe rejects an edge whose assignments read one another
    level: dict[str, int] = {}
    for key, value in head.items():
        level[key] = 1 + max((level[n] for n in names_read_by(value) if n in level), default=-1)
    first = sdfg.start_block
    for depth in reversed(range(max(level.values()) + 1)):
        assignments = {key: value for key, value in head.items() if level[key] == depth}
        first = sdfg.add_state_before(first, f"symbol_head_{depth}", is_start_block=True, assignments=assignments)
    return len(head)


@properties.make_properties
@transformation.explicit_cf_compatible
class HoistSymbolAssignments(ppl.Pass):
    """Fold assignment-only conditionals and hoist straight-line assignments to the start (module docstring)."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.InterstateEdges | ppl.Modifies.States

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.CFG | ppl.Modifies.InterstateEdges))

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: how many conditionals folded plus assignments hoisted, or ``None`` when nothing moved."""
        changed = 0
        for sd in sdfg.all_sdfgs_recursive():
            changed += fold_all(sd)
            changed += hoist_to_head(sd)
        return changed or None
