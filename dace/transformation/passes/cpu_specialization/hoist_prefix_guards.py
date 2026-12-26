# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Test a guard of the leading axes of a collapsed map once per tile of its last axis.

A map ``(p, q)`` shared out by ``collapse`` whose body does nothing unless ``c(p)`` holds tests ``c`` for every
``(p, q)``: OpenMP allows nothing between collapsed loops, and no compiler moves the test out of them. ``q`` is cut
into at most as many tiles as fill the team, and ``c`` is asked once per tile::

    map (p, q):  body                 map (p, t):  if c(p):  map q in tile t (sequential):  body

``(p, t)`` has as many iterations as ``(p, q)`` or enough for every thread, so no parallelism is lost.
"""

import ast
import copy

from ordered_set import OrderedSet

from dace import SDFG, data, dtypes, properties, symbolic
from dace.frontend.python import astutils
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, SDFGState
from dace.transformation import helpers, transformation
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow import MapCollapse, MapExpansion, StripMining
from dace.transformation.passes.cpu_specialization.machine import ITERATIONS_PER_THREAD, topology

#: Expression nodes a hoisted test may consist of: none of them calls anything
PURE_NODES = (
    ast.Name,
    ast.Constant,
    ast.Compare,
    ast.BoolOp,
    ast.UnaryOp,
    ast.BinOp,
    ast.Subscript,
    ast.Tuple,
    ast.expr_context,
    ast.boolop,
    ast.unaryop,
    ast.operator,
    ast.cmpop,
)


class Namespace:
    """What the names of one SDFG inside a map body mean in the scope of the map; a name without a meaning is absent."""

    def __init__(self, sdfg: SDFG, meaning: dict[str, ast.expr]) -> None:
        self.sdfg = sdfg
        self.meaning = meaning
        self.assigned: dict[str, OrderedSet[str]] = {}
        for edge in sdfg.all_interstate_edges():
            for name, value in edge.data.assignments.items():
                self.assigned.setdefault(name, OrderedSet()).add(value)

    def translate(self, expr: ast.expr, seen: tuple[str, ...] = ()) -> ast.expr | None:
        """``expr`` in the names of the map's scope, or None if a name has no single meaning there."""
        if any(not isinstance(node, PURE_NODES) for node in ast.walk(expr)):
            return None
        namespace = self

        class Rename(ast.NodeTransformer):
            failed = False

            def visit_Name(self, node: ast.Name) -> ast.expr:
                value = namespace.value(node.id, seen)
                self.failed |= value is None
                return node if value is None else copy.deepcopy(value)

        rename = Rename()
        result = rename.visit(copy.deepcopy(expr))
        return None if rename.failed else result

    def value(self, name: str, seen: tuple[str, ...]) -> ast.expr | None:
        if name in self.meaning:
            return self.meaning[name]
        values = self.assigned.get(name)
        if values is None or len(values) != 1 or name in seen:
            return None
        return self.translate(ast.parse(values[0], mode="eval").body, (*seen, name))

    def child(self, state: SDFGState, node: nodes.NestedSDFG, written: OrderedSet[str]) -> "Namespace":
        """The namespace of ``node``: symbols through its mapping, and containers it receives whole."""
        child = Namespace(node.sdfg, {})
        for name, value in node.symbol_mapping.items():
            if name in child.assigned:  # the nested SDFG redefines it: it has no single meaning
                child.assigned[name] = OrderedSet()
                continue
            translated = self.translate(ast.parse(symbolic.symstr(value, cpp_mode=False), mode="eval").body)
            if translated is not None:
                child.meaning[name] = translated
        for edge in state.in_edges(node):
            if edge.data.is_empty() or edge.data.data not in self.meaning:
                continue
            outer = self.meaning[edge.data.data]
            inner = node.sdfg.arrays[edge.dst_conn]
            desc = state.sdfg.arrays[edge.data.data]
            # A nested array of the outer shape is indexed as the outer one: the memlet only says what is accessed
            array = isinstance(desc, data.Array) and not isinstance(desc, data.View)
            if array and inner.shape == desc.shape and outer.id not in written:
                child.meaning[edge.dst_conn] = outer
        return child


def meet(first: OrderedSet[str] | None, second: OrderedSet[str] | None) -> OrderedSet[str] | None:
    """The terms of both; None stands for every term (there is nothing to gate or to evaluate)."""
    if first is None or second is None:
        return second if first is None else first
    return first & second


def gates(region: ControlFlowRegion, names: Namespace, written: OrderedSet[str]) -> OrderedSet[str] | None:
    """Terms that each gate every effect of ``region``: where one is false the region changes nothing but its own
    transients. None when the region has no effect at all."""
    result = None
    for block in region.nodes():
        if isinstance(block, SDFGState):
            result = meet(result, state_gates(block, names, written))
        elif isinstance(block, ConditionalBlock):
            for condition, branch in block.branches:
                inner = gates(branch, names, written)
                if inner is None or condition is None:
                    result = meet(result, inner)
                    continue
                terms = astutils.conjuncts(ast.parse(condition.as_string, mode="eval").body)
                translated = (names.translate(term) for term in terms)
                result = meet(result, inner | OrderedSet(ast.unparse(t) for t in translated if t is not None))
        elif isinstance(block, ControlFlowRegion):
            result = meet(result, gates(block, names, written))
        else:  # break, continue, return
            return OrderedSet()
    return result


def state_gates(state: SDFGState, names: Namespace, written: OrderedSet[str]) -> OrderedSet[str] | None:
    """:func:`gates` of one state."""
    result = None
    for node in state.nodes():
        if isinstance(node, nodes.NestedSDFG):
            result = meet(result, gates(node.sdfg, names.child(state, node, written), written))
        elif isinstance(node, nodes.CodeNode) and node.has_side_effects(state.sdfg):
            return OrderedSet()
        elif isinstance(node, nodes.Tasklet) and (
            node.language != dtypes.Language.Python or all(edge.data.is_empty() for edge in state.out_edges(node))
        ):  # what such a tasklet does besides writing its outputs is unknown
            return OrderedSet()
        elif isinstance(node, nodes.AccessNode):
            desc = node.desc(state.sdfg)
            if desc.transient and not desc.lifetime.outlives_call:
                continue
            for edge in state.in_edges(node):
                # A nested SDFG's writes are judged by the guards inside it
                if not edge.data.is_empty() and not isinstance(state.memlet_path(edge)[0].src, nodes.NestedSDFG):
                    return OrderedSet()
    return result


def subscripts(expr: ast.expr) -> OrderedSet[str]:
    return OrderedSet(ast.unparse(node) for node in ast.walk(expr) if isinstance(node, ast.Subscript))


def evaluated(region: ControlFlowRegion, names: Namespace, written: OrderedSet[str]) -> OrderedSet[str]:
    """Element reads every execution of ``region`` performs, so performing one earlier stays in bounds."""
    reads: OrderedSet[str] = OrderedSet()
    if any(region.out_degree(block) > 1 for block in region.nodes()):
        return reads
    for edge in region.edges():
        if not edge.data.is_unconditional():
            return OrderedSet()
        for value in edge.data.assignments.values():
            translated = names.translate(ast.parse(value, mode="eval").body)
            if translated is not None:
                reads |= subscripts(translated)
    for block in region.nodes():
        if isinstance(block, SDFGState):
            for node in block.nodes():
                if isinstance(node, nodes.NestedSDFG) and block.entry_node(node) is None:
                    reads |= evaluated(node.sdfg, names.child(block, node, written), written)
        elif isinstance(block, ConditionalBlock) and block.branches[-1][0] is None:
            arms = [evaluated(arm[1], names, written) for arm in block.branches]
            reads |= OrderedSet.intersection(*arms)
        elif isinstance(block, ControlFlowRegion) and not isinstance(block, LoopRegion):
            reads |= evaluated(block, names, written)
    return reads


def prefix_guard(state: SDFGState, entry: nodes.MapEntry) -> str | None:
    """The test of the leading axes of ``entry`` without which its body has no effect, or None."""
    *prefix, last = entry.map.params
    body = [node for node in state.scope_children()[entry] if node is not state.exit_node(entry)]
    if len(body) != 1 or not isinstance(body[0], nodes.NestedSDFG):
        return None
    written = OrderedSet(e.data.data for e in state.out_edges(state.exit_node(entry)) if not e.data.is_empty())
    scope = set(map(str, state.symbols_defined_at(entry))) | set(entry.map.params)
    meaning = {name: ast.Name(id=name) for name in [*scope, *state.sdfg.arrays]}
    names = Namespace(state.sdfg, meaning).child(state, body[0], written)
    terms = gates(body[0].sdfg, names, written)
    if not terms:
        return None
    reads = evaluated(body[0].sdfg, names, written)
    chosen = []
    for term in terms:
        tree = ast.parse(term, mode="eval").body
        free = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        if free & set(prefix) and last not in free and subscripts(tree) <= reads:
            chosen.append(term)
    return " and ".join(f"({term})" for term in chosen) or None


def candidate(state: SDFGState, entry: nodes.MapEntry, tiles: int) -> str | None:
    """The guard to hoist out of the collapsed map ``entry``, or None."""
    params, ranges = entry.map.params, entry.map.range
    if entry.map.schedule != dtypes.ScheduleType.CPU_Multicore or entry.map.collapse != len(params) or len(params) < 2:
        return None
    begin, end, step = ranges[-1]
    size = end - begin + 1
    bounds = OrderedSet(str(s) for bound in (begin, end) for s in symbolic.pystr_to_symbolic(bound).free_symbols)
    if step != 1 or bounds & OrderedSet(params) or (not symbolic.issymbolic(size) and size <= tiles):
        return None
    return prefix_guard(state, entry)


def hoist(state: SDFGState, entry: nodes.MapEntry, condition: str, tiles: int) -> None:
    """``map (p, q): body`` becomes ``map (p, t): if condition: map q in tile t: body``."""
    sdfg = state.sdfg
    split = len(entry.map.params) - 1
    size = entry.map.range.size_exact()[-1]
    MapExpansion.apply_to(
        sdfg,
        map_entry=entry,
        options={"inner_schedule": dtypes.ScheduleType.Sequential, "split_at": split},
        save=False,
    )
    (inner,) = [n for n in state.scope_children()[entry] if isinstance(n, nodes.MapEntry)]
    tile_map = StripMining.apply_to(
        sdfg,
        map_entry=inner,
        options={
            "dim_idx": 0,
            "tile_size": symbolic.pystr_to_symbolic(f"Min({tiles}, {symbolic.symstr(size)})"),
            "tiling_type": dtypes.TilingType.NumberOfTiles,
        },
        save=False,
    )
    (tile,) = [n for n in state.nodes() if isinstance(n, nodes.MapEntry) and n.map is tile_map]
    tile_map.schedule = entry.map.schedule  # collapsed into the map that opens the team
    MapCollapse.apply_to(sdfg, outer_map_entry=entry, inner_map_entry=tile, save=False)
    (merged,) = [n for n in state.nodes() if n is state.entry_node(inner)]
    merged.map.collapse = split + 1
    nest = helpers.nest_state_subgraph(sdfg, state, state.scope_subgraph(inner))
    body = nest.sdfg
    (start,) = body.nodes()
    body.remove_node(start)
    branch = ControlFlowRegion("prefix_guard_body", sdfg=body)
    branch.add_node(start, is_start_block=True)
    guard = ConditionalBlock("prefix_guard", sdfg=body)
    guard.add_branch(CodeBlock(condition), branch)
    body.add_node(guard, is_start_block=True)
    for name in sorted(guard.used_symbols(all_symbols=True) - body.arrays.keys() - nest.symbol_mapping.keys()):
        body.add_symbol(name, state.symbols_defined_at(nest)[name])
        nest.symbol_mapping[name] = symbolic.pystr_to_symbolic(name)


@properties.make_properties
@transformation.explicit_cf_compatible
class HoistPrefixGuards(ppl.Pass):
    """Tile the last axis of a collapsed CPU map and test the guard of its leading axes once per tile."""

    CATEGORY: str = "CPU Specialization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict) -> int | None:
        """Hoist the leading-axis guard of every collapsed CPU map that has one.

        :param sdfg: The SDFG to transform in place.
        :returns: The number of maps rewritten, or None.
        """
        tiles = ITERATIONS_PER_THREAD * topology().physical_cores
        matches = []
        for node, state in sdfg.all_nodes_recursive():
            if isinstance(node, nodes.MapEntry):
                condition = candidate(state, node, tiles)
                if condition is not None:
                    matches.append((state, node, condition))
        for state, entry, condition in matches:
            hoist(state, entry, condition, tiles)
        return len(matches) or None
