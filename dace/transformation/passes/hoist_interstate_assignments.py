# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``HoistInterstateAssignments``: folds assignment-only conditionals into conditional-expression assignments, then moves
interstate assignments up, one block or one nesting level at a time, until none moves.

- Through a block: ``x = rhs`` on the only edge out of a block moves onto the edges into it (onto a new first state
  before the SDFG's first block) when the block does not read ``x``, changes nothing ``rhs`` reads, and cannot leave
  early (break, continue, return).
- Out of a loop body or a conditional branch: ``x = rhs`` on the edge after the body's or branch's first block moves
  onto the edges into the loop or conditional, through a new state when there is none or when such an edge assigns
  what ``rhs`` reads. ``rhs`` must read nothing the loop or conditional changes. The body or branch may not run, so
  ``x`` must have no other definition and no reader outside the body or branch, every array element ``rhs`` reads
  must be provably in bounds, and every transient ``rhs`` reads must be written on every path to the loop or
  conditional. A transient written only under the guard the assignment sits in is unset where the guard fails, and a
  read there counts as one of an earlier iteration's value, which keeps an enclosing loop sequential.

In single-assignment form (``SymbolSSA``), this gathers the bounds a sequence of loops or maps reads at the head of the
sequence, so no state with only assignments stands between them.
"""

import ast
from collections import defaultdict
from typing import Any

import sympy
from ordered_set import OrderedSet

from dace import SDFG, InterstateEdge, SDFGState, dtypes, properties, symbolic
from dace.frontend.python import astutils
from dace.sdfg import state as cf
from dace.sdfg import utils as sdutil
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes import parse_or_none
from dace.transformation.passes.analysis import analysis

#: Names a block reads (symbols and data) and changes (data it writes, symbols it assigns, loop variables)
Effects = tuple[OrderedSet[str], OrderedSet[str]]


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
    return all(
        not (analysis.names_read_by_text(value) & (assignments.keys() - {key})) for key, value in assignments.items()
    )


_INTEGER_DIVISION_CALLS = frozenset(
    {
        "CMod",
        "FtnMod",
        "PyMod",
        "Mod",
        "c_mod",
        "ftn_mod",
        "py_mod",
        "py_floor",
        "int_floor",
        "int_ceil",
        "PyFloor",
        "__int_floor",
    }
)


def floating(node: ast.expr, sdfg: SDFG) -> bool:
    """Whether ``node`` is definitely floating-point, so ``/`` cannot trap on a zero divisor."""
    if isinstance(node, ast.Constant):
        return isinstance(node.value, float)
    if isinstance(node, ast.Name):
        dtype = sdfg.symbols.get(node.id) or (sdfg.arrays[node.id].dtype if node.id in sdfg.arrays else None)
        return dtype is not None and (dtype in dtypes.FLOAT_TYPES or dtype.is_complex())
    if isinstance(node, ast.Subscript):
        return floating(node.value, sdfg)
    if isinstance(node, ast.UnaryOp):
        return floating(node.operand, sdfg)
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.FloorDiv | ast.Mod):
            return False
        return floating(node.left, sdfg) or floating(node.right, sdfg)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "float":
        return True
    return False


def provably_nonzero(node: ast.expr, sdfg: SDFG) -> bool:
    """Whether ``node`` is a nonzero literal or proven nonzero under the SDFG's symbol facts."""
    expr = parse_or_none.parse_or_none(ast.unparse(node))
    if expr is None:
        return False
    if expr.is_number:
        return expr.is_zero is False
    return symbolic.holds(symbolic.Relation(symbolic.RelationKind.NE, expr, sympy.Integer(0)), sdfg.facts())


def arithmetic_safe(rhs: str, sdfg: SDFG) -> bool:
    """Whether every integer division or modulo in ``rhs`` has a provably nonzero divisor."""
    try:
        tree = ast.parse(rhs.strip(), mode="eval")
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        divisor = None
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.FloorDiv | ast.Mod):
                divisor = node.right
            elif isinstance(node.op, ast.Div) and not (floating(node.left, sdfg) or floating(node.right, sdfg)):
                divisor = node.right
        elif isinstance(node, ast.Call):
            name = (
                node.func.id
                if isinstance(node.func, ast.Name)
                else node.func.attr
                if isinstance(node.func, ast.Attribute)
                else None
            )
            if name in _INTEGER_DIVISION_CALLS and len(node.args) >= 2:
                divisor = node.args[1]
        if divisor is not None and not provably_nonzero(divisor, sdfg):
            return False
    return True


def branch_assignments(region: cf.ControlFlowRegion) -> dict[str, str] | None:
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
    if visited != region.number_of_nodes() or any(not arithmetic_safe(value, region.sdfg) for value in env.values()):
        return None
    return env


def fold_conditional(parent: cf.ControlFlowRegion, block: cf.ConditionalBlock) -> bool:
    """Replaces ``block`` by one edge of conditional-expression assignments; whether it did."""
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


def fold_all(region: cf.ControlFlowRegion) -> int:
    """Folds every assignment-only conditional in ``region`` (not in nested SDFGs). Innermost first, in one pass: a fold
    can only make the conditional around it foldable."""
    blocks = [b for b in region.all_control_flow_blocks() if isinstance(b, cf.ConditionalBlock)]
    return sum(fold_conditional(block.parent_graph, block) for block in reversed(blocks))


def effects(block: cf.ControlFlowBlock) -> Effects:
    if isinstance(block, SDFGState):
        reads, writes = block.read_and_write_sets()
        return OrderedSet(block.free_symbols) | reads, OrderedSet(writes)
    assert isinstance(block, cf.AbstractControlFlowRegion)
    reads = OrderedSet(block.used_symbols(all_symbols=True, with_contents=True))
    changes = OrderedSet(
        b.loop_variable for b in [block, *block.all_control_flow_blocks()] if isinstance(b, cf.LoopRegion)
    )
    for inner in block.all_control_flow_blocks():
        if isinstance(inner, SDFGState):
            inner_reads, inner_writes = inner.read_and_write_sets()
            reads |= inner_reads
            changes |= inner_writes
    for edge in block.all_interstate_edges():
        reads |= edge.data.read_symbols()
        changes |= edge.data.assignments.keys()
    return reads, changes


def speculation_safe(rhs: str, sdfg: SDFG) -> bool:
    """Whether evaluating ``rhs`` where it would not run reads only in-bounds array elements and divides only by
    provably nonzero divisors."""
    if not arithmetic_safe(rhs, sdfg):
        return False
    facts = None
    for subscript in symbolic.pystr_to_symbolic(rhs).atoms(symbolic.Subscript):
        name, *indices = subscript.args
        if str(name) not in sdfg.arrays:
            raise ValueError(f"Interstate assignment value {rhs} reads {name}, which SDFG {sdfg.name} does not declare")
        shape = sdfg.arrays[str(name)].shape
        if len(indices) != len(shape):
            return False
        facts = sdfg.facts() if facts is None else facts
        for index, extent in zip(indices, shape):
            within = (
                symbolic.Relation(symbolic.RelationKind.LE, sympy.Integer(0), index),
                symbolic.Relation(symbolic.RelationKind.LT, index, sympy.sympify(extent)),
            )
            if not all(symbolic.holds(relation, facts) for relation in within):
                return False
    return True


def exits_early(block: cf.ControlFlowBlock) -> bool:
    """Whether ``block`` holds a break, continue or return, which can skip the edge after it."""
    return isinstance(block, cf.AbstractControlFlowRegion) and any(
        isinstance(b, (cf.BreakBlock, cf.ContinueBlock, cf.ReturnBlock)) for b in block.all_control_flow_blocks()
    )


def is_empty_tail(region: cf.ControlFlowRegion, block: cf.ControlFlowBlock) -> bool:
    """Whether every path from ``block`` to the exit of ``region`` consists only of empty states and
    unconditional assignment-free edges, so an assignment entering ``block`` separates no work."""
    seen: set[cf.ControlFlowBlock] = set()
    stack: list[cf.ControlFlowBlock] = [block]
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        if not isinstance(cur, SDFGState) or not cur.is_empty():
            return False
        for edge in region.out_edges(cur):
            if edge.data.assignments or not edge.data.is_unconditional():
                return False
            stack.append(edge.dst)
    return True


def within(block: cf.ControlFlowBlock, region: cf.ControlFlowBlock) -> bool:
    while block is not None and block is not region:
        block = block.parent_graph
    return block is region


def read_sites(sdfg: SDFG) -> dict[str, list[cf.ControlFlowBlock]]:
    """Every block whose own code reads each name: a state, a loop or conditional by its header, a region by its
    edges."""
    sites: dict[str, list[cf.ControlFlowBlock]] = defaultdict(list)
    for region in sdfg.all_control_flow_regions():
        if isinstance(region, (cf.LoopRegion, cf.ConditionalBlock)):
            for name in region.used_symbols(all_symbols=True, with_contents=False):
                sites[name].append(region)
        for block in region.nodes():
            if isinstance(block, SDFGState):
                for name in block.free_symbols:
                    sites[name].append(block)
        for edge in region.edges():
            for name in edge.data.read_symbols():
                sites[name].append(region)
    return sites


class Hoister:
    """The moves of one SDFG (not its nested SDFGs). A move only adds read sites and only drops changes from the block
    it leaves, so the analyses stay valid but for that block's effects."""

    __slots__ = ("sdfg", "single", "sites", "memo", "idoms")

    def __init__(self, sdfg: SDFG) -> None:
        self.sdfg = sdfg
        values: dict[str, OrderedSet[str]] = defaultdict(OrderedSet)
        for edge in sdfg.all_interstate_edges():
            for name, rhs in edge.data.assignments.items():
                values[name].add(str(rhs))
        loop_variables = OrderedSet(
            b.loop_variable for b in sdfg.all_control_flow_blocks() if isinstance(b, cf.LoopRegion)
        )
        #: Symbols every assignment gives the same value, and no loop iterates
        self.single = OrderedSet(name for name, rhs in values.items() if len(rhs) == 1 and name not in loop_variables)
        self.sites: dict[str, list[cf.ControlFlowBlock]] | None = None
        self.memo: dict[cf.ControlFlowBlock, Effects] = {}
        #: Immediate dominators per region, dropped where a move adds a state
        self.idoms: dict[cf.ControlFlowRegion, dict[cf.ControlFlowBlock, cf.ControlFlowBlock]] = {}

    def effects(self, block: cf.ControlFlowBlock) -> Effects:
        if block not in self.memo:
            self.memo[block] = effects(block)
        return self.memo[block]

    def read_outside(self, name: str, region: cf.ControlFlowRegion) -> bool:
        if self.sites is None:
            self.sites = read_sites(self.sdfg)
        return any(not within(site, region) for site in self.sites[name])

    def dominators(self, region: cf.ControlFlowRegion) -> dict[cf.ControlFlowBlock, cf.ControlFlowBlock]:
        if region not in self.idoms:
            self.idoms[region] = sdutil.immediate_dominators(region.nx, region.start_block)
        return self.idoms[region]

    def writes(self, block: cf.ControlFlowBlock, name: str) -> bool:
        """Whether running ``block`` writes ``name``; a loop counts as its body."""
        if isinstance(block, SDFGState):
            return name in block.read_and_write_sets()[1]
        if isinstance(block, cf.ConditionalBlock):
            return block.branches[-1][0] is None and all(self.writes(region, name) for _, region in block.branches)
        exits = [b for b in block.nodes() if block.out_degree(b) == 0]
        return bool(exits) and all(self.written_up_to(block, b, name) for b in exits)

    def written_up_to(self, region: cf.ControlFlowRegion, block: cf.ControlFlowBlock, name: str) -> bool:
        """Whether a block of ``region`` that every path to the end of ``block`` runs writes ``name``."""
        return any(self.writes(b, name) for b in analysis.dominator_chain(self.dominators(region), block))

    def written_before(self, block: cf.ControlFlowBlock, name: str) -> bool:
        """Whether every path from the start of the SDFG to ``block`` writes ``name``."""
        while not isinstance(block, SDFG):
            region = block.parent_graph
            if not isinstance(region, cf.ConditionalBlock) and block is not region.start_block:
                if self.written_up_to(region, self.dominators(region)[block], name):
                    return True
            block = region
        return False

    def movable(
        self,
        befores: list[InterstateEdge],
        after: InterstateEdge,
        passed: Effects,
        leaving: cf.ControlFlowRegion | None,
    ) -> list[str]:
        """The assignments of ``after`` that can move onto ``befores`` past code with the ``passed`` effects, out of
        the loop body or branch ``leaving`` if given."""
        if not after.is_unconditional():
            return []
        reads, changes = passed
        # The code passed and the edges before must not see the old value
        sees = OrderedSet(reads)
        for before in befores:
            sees |= before.read_symbols()
            sees |= before.assignments.keys()
        names = []
        for name, rhs in after.assignments.items():
            rhs_reads = analysis.names_read_by_text(str(rhs))
            # A self-updating recurrence step (e.g. ``j = j >> 1``) cannot leave its loop or fold
            # onto an initializer; hoisting it only inserts a barrier between earlier states.
            if name in sees or name in rhs_reads or rhs_reads & changes:
                continue
            if leaving is not None and not self.may_run_unguarded(name, str(rhs), leaving):
                continue
            names.append(name)
        return names

    def may_run_unguarded(self, name: str, rhs: str, region: cf.ControlFlowRegion) -> bool:
        """Whether ``name = rhs`` may run even where the loop body or branch ``region`` does not."""
        if name not in self.single or self.read_outside(name, region) or not speculation_safe(rhs, region.sdfg):
            return False
        outer = region.parent_graph if isinstance(region.parent_graph, cf.ConditionalBlock) else region
        arrays = region.sdfg.arrays
        return all(
            self.written_before(outer, read)
            for read in analysis.names_read_by_text(rhs)
            if read in arrays and arrays[read].transient
        )

    def land(
        self, region: cf.ControlFlowRegion, block: cf.ControlFlowBlock, after: InterstateEdge, names: list[str]
    ) -> int:
        """Moves ``names`` from ``after`` so they run on every entry to ``block`` of ``region``."""
        if not names:
            return 0
        moved = {name: after.assignments.pop(name) for name in names}
        reads = OrderedSet(n for rhs in moved.values() for n in analysis.names_read_by_text(str(rhs)))
        in_edges = region.in_edges(block)
        # One suffix: a hoist state fused into ``block`` comes back as its label
        label = f"{block.label.split('_hoist')[0]}_hoist"
        if not in_edges:
            self.idoms.pop(region, None)
            region.add_edge(region.add_state(label, is_start_block=True), block, InterstateEdge(assignments=moved))
        elif any(reads & e.data.assignments.keys() for e in in_edges):
            self.idoms.pop(region, None)
            region.add_state_before(block, label, assignments=moved)
        else:
            for e in in_edges:
                e.data.assignments.update(moved)
        if self.sites is not None:
            for name in reads:
                self.sites[name].append(region)
        return len(names)

    def can_leave(self, region: cf.ControlFlowRegion, name: str, rhs: str) -> bool:
        """Whether ``name = rhs`` can escape ``region`` via :meth:`leave`."""
        if not (isinstance(region, cf.LoopRegion) or isinstance(region.parent_graph, cf.ConditionalBlock)):
            return False
        outer = region.parent_graph if isinstance(region.parent_graph, cf.ConditionalBlock) else region
        parent = outer.parent_graph
        if not parent.in_edges(outer) and parent.start_block is not outer:
            return False
        if not self.may_run_unguarded(name, rhs, region):
            return False
        reads = self.effects(region)[0] | OrderedSet(outer.used_symbols(all_symbols=True, with_contents=False))
        if name in reads:
            return False
        if analysis.names_read_by_text(rhs) & self.effects(outer)[1]:
            return False
        return True

    def sift_through(self, region: cf.ControlFlowRegion, block: cf.ControlFlowBlock) -> int:
        """Moves assignments from the edge after ``block`` to the edges before it."""
        if region.out_degree(block) != 1 or not region.out_edges(block)[0].data.assignments:
            return 0
        befores = [e.data for e in region.in_edges(block)]
        # Only the SDFG's first block gains a state before it, and only once
        if not befores and (region is not self.sdfg or (isinstance(block, SDFGState) and block.is_empty())):
            return 0
        # Only a state passes: a loop or conditional keeps the assignments after it (final values, recurrence steps)
        if not isinstance(block, SDFGState) or exits_early(block):
            return 0
        out_edge = region.out_edges(block)[0]
        after = out_edge.data
        reads, changes = self.effects(block)
        # Joining the edge before, a value must not read what that edge assigns
        changes = changes | OrderedSet(name for before in befores for name in before.assignments)
        names = self.movable(befores, after, (reads, changes), None)
        # An assignment on a terminal edge to an empty tail separates no work; hoisting it back into
        # the region would only split fusible states unless it can actually leave the region.
        if names and is_empty_tail(region, out_edge.dst):
            names = [name for name in names if self.can_leave(region, name, str(after.assignments[name]))]
        return self.land(region, block, after, names)

    def leave(self, region: cf.ControlFlowRegion) -> int:
        """Moves the assignments on the edge after the first block of ``region``, a loop body or a conditional branch,
        to the edges before the loop or the conditional."""
        outer = region.parent_graph if isinstance(region.parent_graph, cf.ConditionalBlock) else region
        parent, first = outer.parent_graph, region.start_block
        if region.in_degree(first) != 0 or region.out_degree(first) != 1:
            return 0
        after = region.out_edges(first)[0].data
        befores = [e.data for e in parent.in_edges(outer)]
        if not after.assignments or (not befores and parent.start_block is not outer):
            return 0
        reads = self.effects(first)[0] | OrderedSet(outer.used_symbols(all_symbols=True, with_contents=False))
        names = self.movable(befores, after, (reads, self.effects(outer)[1]), region)
        if names:
            self.memo.pop(outer, None)
            self.memo.pop(region, None)
        return self.land(parent, outer, after, names)

    def sweep(self) -> int:
        moved = 0
        for region in list(self.sdfg.all_control_flow_regions()):
            if isinstance(region, cf.ConditionalBlock):
                continue
            moved += sum(self.sift_through(region, block) for block in list(region.nodes()))
            if isinstance(region, cf.LoopRegion) or isinstance(region.parent_graph, cf.ConditionalBlock):
                moved += self.leave(region)
        return moved


@properties.make_properties
@transformation.explicit_cf_compatible
class HoistInterstateAssignments(ppl.Pass):
    """Folds assignment-only conditionals, then moves interstate assignments up through the blocks that neither read
    their symbol nor change what they read, and out of the loops and conditional branches they do not depend on
    (module docstring). Returns the number of folds and assignment moves."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.InterstateEdges | ppl.Modifies.States

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.CFG | ppl.Modifies.InterstateEdges))

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        changed = 0
        for nested in sdfg.all_sdfgs_recursive():
            changed += fold_all(nested)
            hoister = Hoister(nested)
            while step := hoister.sweep():
                changed += step
        return changed or None
