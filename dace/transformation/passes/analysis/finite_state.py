# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Is a loop-carried symbol the state of a finite-state machine?

A loop that chains through one symbol is sequential by construction::

    for i in range(N):
        state = trans[state, symbols[i]]
        counts[state] += 1

No subset test removes that dependence: it is on the VALUE of ``state``. The loop is still a scan, because
composing transitions is associative. It is a scan with a carry of bounded size when ``state`` takes finitely many
values: a block of iterations is then the table of its end state per start state, and two tables compose by
lookup. This module decides when the state is finite, and which part of the body computes it.

WHAT IS PROVEN. Every iteration reads ``state`` as an index into a dimension of extent ``E`` (``trans[state, ...]``)
on the straight-line prefix of its body, before anything assigns ``state``. A program whose accesses stay in bounds
therefore has ``0 <= index(state) < E`` at every iteration, including the first, whose ``state`` is the value the
loop is entered with. z3 proves that this constraint confines ``state`` to ``count`` values starting at ``base``,
for every value of the program's other symbols. The in-bounds precondition is the program's own: a run that reads
out of bounds has no defined result to preserve.

WHAT THE STEP IS. The assignments ``state`` depends on, through data and through the conditions that guard them,
form the step ``state' = f(state, i)``. The step may read only arrays the loop does not write, so running it on
any start state, in any order, reads the values the loop would have read. Everything else in the body (the
``counts`` update) stays in the loop, which no longer carries ``state`` once each iteration reads its start state
from the scan.
"""

import ast
import copy
from dataclasses import dataclass
from typing import Any

import sympy

from dace import SDFG, dtypes, symbolic
from dace.optionals import required
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, ControlFlowRegion, LoopRegion, SDFGState
from dace.transformation.passes.analysis import canon_stats, loop_analysis, smt_dependence
from dace.transformation.passes.analysis.array_facts import scalar_like


@dataclass(frozen=True, slots=True)
class StepSlice:
    """A loop's carried symbol and the part of its body that computes it.

    :ivar symbol: the carried symbol.
    :ivar values: every symbol and scalar the step defines, ``symbol`` included.
    :ivar tables: the containers the step reads; the loop defines none of them.
    """

    symbol: str
    values: frozenset[str]
    tables: frozenset[str]


@dataclass(frozen=True, slots=True)
class FiniteState:
    """A loop's finite carried state: ``count`` values from ``base``.

    :ivar step: the state and the slice that computes it.
    :ivar base: the smallest value the state takes.
    :ivar count: how many values it takes.
    """

    step: StepSlice
    base: sympy.Basic
    count: sympy.Basic


@dataclass(frozen=True, slots=True)
class Subscript:
    """One ``array[index, ...]`` read inside an expression."""

    array: str
    indices: tuple[str, ...]


def subscripts(text: str) -> list[Subscript]:
    """Every subscripted read in the Python expression ``text``."""
    found: list[Subscript] = []
    for node in ast.walk(ast.parse(text, mode="eval")):
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            index = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            found.append(Subscript(node.value.id, tuple(ast.unparse(part) for part in index)))
    return found


def names(text: str) -> set[str]:
    """Every name the expression or statement ``text`` mentions, array names included."""
    return {node.id for node in ast.walk(ast.parse(text)) if isinstance(node, ast.Name)}


def straight_chain(region: ControlFlowRegion) -> list[ControlFlowBlock] | None:
    """The blocks of ``region`` in execution order, if they run one after the other on unconditional edges."""
    start = region.start_block
    chain = [start]
    while region.out_degree(chain[-1]) == 1:
        edge = region.out_edges(chain[-1])[0]
        if not edge.data.is_unconditional():
            return None
        chain.append(edge.dst)
    if region.out_degree(chain[-1]) != 0 or len(chain) != region.number_of_nodes():
        return None
    return chain


def chain_edge_assignments(region: ControlFlowRegion, block: ControlFlowBlock) -> list[tuple[str, str]]:
    """The assignments on ``block``'s one outgoing edge, in evaluation order; none after the last block."""
    edges = region.out_edges(block)
    return list(edges[0].data.assignments.items()) if edges else []


def assignments_in(region: ControlFlowRegion) -> list[tuple[str, str]]:
    """Every interstate assignment anywhere in ``region``."""
    return [(lhs, rhs) for edge in region.all_interstate_edges() for lhs, rhs in edge.data.assignments.items()]


def assigns(block: ControlFlowBlock, symbol: str) -> bool:
    """Whether ``block`` assigns ``symbol`` on an edge inside it."""
    if not isinstance(block, ControlFlowRegion):
        return False
    return any(lhs == symbol for lhs, rhs in assignments_in(block))


def carried_symbols(loop: LoopRegion, chain: list[ControlFlowBlock]) -> list[str]:
    """The symbols the body assigns and reads, in some iteration, before assigning them."""
    assigned = {lhs for lhs, rhs in assignments_in(loop)}
    defined: set[str] = set()
    carried: list[str] = []
    for block in chain:
        carried += sorted((block.free_symbols & assigned) - defined)
        for lhs, rhs in chain_edge_assignments(loop, block):
            carried += sorted((names(rhs) & assigned) - defined)
            defined.add(lhs)
    return list(dict.fromkeys(carried))


def definitions(region: ControlFlowRegion) -> list[tuple[str, set[str]]]:
    """Every value ``region`` defines with the names it reads: interstate assignments, tasklet writes and copies."""
    found = [(lhs, names(rhs)) for lhs, rhs in assignments_in(region)]
    for state in (block for block in region.all_control_flow_blocks() if isinstance(block, SDFGState)):
        for node in state.nodes():
            if isinstance(node, nodes.Tasklet):
                reads = {edge.data.data for edge in state.in_edges(node) if not edge.data.is_empty()}
                reads |= set(node.free_symbols)
                found += [(edge.data.data, reads) for edge in state.out_edges(node) if not edge.data.is_empty()]
        found += [
            (edge.dst.data, {edge.src.data})
            for edge in state.edges()
            if isinstance(edge.src, nodes.AccessNode) and isinstance(edge.dst, nodes.AccessNode)
        ]
    return found


def defines(region: ControlFlowRegion, needed: set[str]) -> bool:
    """Whether ``region`` defines a ``needed`` value."""
    return any(lhs in needed for lhs, reads in definitions(region))


def guarded_assignments(region: ControlFlowRegion, needed: set[str]) -> set[str]:
    """The names read by the conditions that guard a definition of a ``needed`` value."""
    guards: set[str] = set()
    for block in region.all_control_flow_blocks():
        if isinstance(block, LoopRegion) and defines(block, needed):
            for statement in (block.loop_condition, block.init_statement, block.update_statement):
                guards |= names(statement.as_string) if statement is not None else set()
        if not isinstance(block, ConditionalBlock):
            continue
        for condition, branch in block.branches:
            if condition is not None and defines(branch, needed):
                guards |= names(condition.as_string)
    for edge in region.all_interstate_edges():
        if not edge.data.is_unconditional() and any(lhs in needed for lhs in edge.data.assignments):
            guards |= names(edge.data.condition.as_string)
    return guards


def step_slice(loop: LoopRegion, symbol: str) -> tuple[frozenset[str], frozenset[str]] | None:
    """The values ``symbol`` depends on inside ``loop``, through definitions and the guards around them, and the
    containers it reads that the loop does not define. ``None`` when it depends on a non-scalar container the loop
    writes, which the step could not recompute alone."""
    containers = loop.sdfg.arrays
    found = definitions(loop)
    defined = {lhs for lhs, reads in found}
    needed = {symbol}
    reads: set[str] = set()
    while True:
        for lhs, used in found:
            if lhs in needed:
                reads |= used
        reads |= guarded_assignments(loop, needed)
        grown = needed | (reads & defined)
        if grown == needed:
            break
        needed = grown
    if any(name in containers and not scalar_like(containers[name]) for name in needed):
        return None
    return frozenset(needed), frozenset(name for name in reads - defined if name in containers)


def unit_offset(index: str, symbol: str) -> sympy.Basic | None:
    """``c`` when ``index`` is ``symbol + c`` with ``c`` free of ``symbol``, else ``None``."""
    expr = symbolic.pystr_to_symbolic(index)
    sym = symbolic.pystr_to_symbolic(symbol)
    if sympy.simplify(sympy.diff(expr, sym) - 1) != 0:
        return None
    offset = sympy.simplify(expr - sym)
    return None if sym in offset.free_symbols else offset


def proves_range(
    index: str,
    extent: sympy.Basic,
    symbol: str,
    base: sympy.Basic,
    count: sympy.Basic,
    guard: str | None = None,
    otherwise: str | None = None,
) -> bool:
    """z3: ``0 <= index < extent`` confines ``symbol`` to ``[base, base + count)`` for every other symbol. With
    ``guard``, ``index`` is read where ``guard`` holds and ``otherwise`` where it fails."""
    if not smt_dependence.has_z3():
        return False
    z3 = smt_dependence.z3
    cache: dict[str, Any] = {}
    arrays: dict[str, Any] = {}

    def z3_of(text: str) -> Any:  # z3 terms are untyped (optional dependency)
        return smt_dependence._sympy_to_z3(symbolic.pystr_to_symbolic(text), cache, arrays)

    term = z3_of(index)
    bound = smt_dependence._sympy_to_z3(sympy.sympify(extent), cache, arrays)
    low = smt_dependence._sympy_to_z3(sympy.sympify(base), cache, arrays)
    size = smt_dependence._sympy_to_z3(sympy.sympify(count), cache, arrays)
    state = z3_of(symbol)
    if term is None or bound is None or low is None or size is None or state is None:
        return False
    in_bounds = z3.And(0 <= term, term < bound)
    if guard is not None:
        holds = smt_dependence._bool_to_z3(symbolic.pystr_to_symbolic(guard), cache, arrays)
        other = z3_of(required(otherwise))
        if holds is None or other is None:
            return False
        in_bounds = z3.And(z3.Implies(holds, in_bounds), z3.Implies(z3.Not(holds), z3.And(0 <= other, other < bound)))
    return smt_dependence.prove_unsat(in_bounds, z3.And(low <= state, state < low + size)) is True


def short_circuit_guard(
    region: ControlFlowRegion, block: ControlFlowBlock, follower: ControlFlowBlock | None
) -> str | None:
    """The condition of ``block`` when it is the frontend's short-circuit ``if`` (``t = a; if a: t = b``) deciding the
    ``while t`` loop ``follower``: where the condition fails, ``t`` stays false and the loop runs no iteration."""
    if not (isinstance(block, ConditionalBlock) and len(block.branches) == 1 and isinstance(follower, LoopRegion)):
        return None
    condition, body = block.branches[0]
    flag = follower.loop_condition.as_string.strip()
    if condition is None or follower.loop_variable or not flag.isidentifier():
        return None
    entering, leaving = region.in_edges(block), region.edges_between(block, follower)
    if len(entering) != 1 or len(leaving) != 1 or flag in leaving[0].data.assignments:
        return None
    if not leaving[0].data.is_unconditional() or flag not in entering[0].data.assignments:
        return None
    entered = symbolic.pystr_to_symbolic(entering[0].data.assignments[flag])
    return condition.as_string if entered == symbolic.pystr_to_symbolic(condition.as_string) else None


def table_reads(
    text: str, symbol: str, shapes: dict[str, tuple[Any, ...]]
) -> list[tuple[str, sympy.Basic, sympy.Basic]]:
    """Each index of a table read in ``text`` that is ``symbol`` plus an offset, with that offset and its extent."""
    found = []
    for read in subscripts(text):
        if read.array not in shapes or len(read.indices) != len(shapes[read.array]):
            continue
        for dim, index in enumerate(read.indices):
            if symbol in names(index):
                offset = unit_offset(index, symbol)
                if offset is not None:
                    found.append((index, offset, shapes[read.array][dim]))
    return found


def index_bound(
    loop: LoopRegion, chain: list[ControlFlowBlock], symbol: str, shapes: dict[str, tuple[Any, ...]]
) -> tuple[sympy.Basic, sympy.Basic] | None:
    """``(base, count)`` from the first read that indexes a table with ``symbol`` on the body's straight-line prefix,
    before anything assigns ``symbol``. A read under a short-circuit ``if`` counts with a read on the path where its
    condition fails, which skips the ``while`` loop after it (:func:`short_circuit_guard`)."""
    guard: str | None = None
    guarded: list[tuple[str, sympy.Basic, sympy.Basic]] = []
    skipped: ControlFlowBlock | None = None
    for position, block in enumerate(chain):
        follower = chain[position + 1] if position + 1 < len(chain) else None
        found = short_circuit_guard(loop, block, follower) if guard is None else None
        if found is not None:
            assert isinstance(block, ConditionalBlock)
            branch = block.branches[0][1]
            if assigns(branch, symbol):
                return None
            guard, skipped = found, follower
            guarded = [read for assigned, rhs in assignments_in(branch) for read in table_reads(rhs, symbol, shapes)]
        elif block is not skipped and assigns(block, symbol):
            return None
        for lhs, rhs in chain_edge_assignments(loop, block):
            for index, offset, extent in table_reads(rhs, symbol, shapes):
                if guard is None and proves_range(index, extent, symbol, -offset, extent):
                    return -offset, extent
                for inner, inner_offset, inner_extent in guarded if guard is not None else []:
                    if (inner_offset, inner_extent) == (offset, extent) and proves_range(
                        inner, extent, symbol, -offset, extent, guard, index
                    ):
                        return -offset, extent
            if lhs == symbol:
                return None
    return None


def state_io(state: SDFGState) -> tuple[set[str], set[str]]:
    """``(reads from outside, writes)`` of the containers ``state`` touches, ignoring internal value passing."""
    reads: set[str] = set()
    writes: set[str] = set()
    for data_node in state.data_nodes():
        incoming = any(not edge.data.is_empty() for edge in state.in_edges(data_node))
        outgoing = any(not edge.data.is_empty() for edge in state.out_edges(data_node))
        if incoming:
            writes.add(data_node.data)
        if outgoing and not incoming:
            reads.add(data_node.data)
    arrays = state.sdfg.arrays
    for node in state.nodes():
        if not isinstance(node, nodes.Tasklet) or node.code.language is not dtypes.Language.Python:
            continue
        conns = set(node.in_connectors) | set(node.out_connectors)
        for name in names(node.code.as_string):
            if name not in conns and name in arrays and scalar_like(arrays[name]):
                reads.add(name)
    return reads, writes


def block_io(block: ControlFlowBlock) -> tuple[set[str], set[str]]:
    """``(reads from outside, definitely written)`` scalar containers of one control-flow block."""
    if isinstance(block, SDFGState):
        return state_io(block)
    if isinstance(block, ConditionalBlock):
        reads: set[str] = set()
        arrays = block.sdfg.arrays
        branches: list[tuple[set[str], set[str]]] = []
        for condition, branch in block.branches:
            if condition is not None:
                reads.update(
                    name for name in names(condition.as_string) if name in arrays and scalar_like(arrays[name])
                )
            branches.append(chain_io(list(branch.nodes())))
        branch_reads = set().union(*(found[0] for found in branches)) if branches else set()
        if any(condition is None for condition, _ in block.branches):
            definite = set.intersection(*(found[1] for found in branches)) if branches else set()
        else:
            definite = set()
        return reads | branch_reads, definite
    if isinstance(block, LoopRegion):
        chain = straight_chain(block)
        if chain is None:
            return set(), set()
        return chain_io(chain)
    if isinstance(block, ControlFlowRegion):
        return chain_io(list(block.nodes()))
    return set(), set()


def chain_io(blocks: list[ControlFlowBlock]) -> tuple[set[str], set[str]]:
    """``(reads from outside, definitely written)`` of a sequence of blocks in execution order."""
    defined: set[str] = set()
    exposed: set[str] = set()
    written: set[str] = set()
    for block in blocks:
        reads, writes = block_io(block)
        exposed |= reads - defined
        written |= writes
        defined |= writes
    return exposed, written


def carried_scalars(loop: LoopRegion, chain: list[ControlFlowBlock]) -> list[str]:
    """The scalar containers the body reads from an earlier iteration and writes itself, in name order."""
    exposed, _ = chain_io(chain)
    written = {lhs for lhs, _ in definitions(loop)}
    return sorted(
        name for name in exposed & written if name in loop.sdfg.arrays and scalar_like(loop.sdfg.arrays[name])
    )


def step_slices(loop: LoopRegion) -> list[StepSlice]:
    """Every carried symbol or scalar of ``loop`` whose step reads no other carried value, with that step.

    Empty when the body is not a straight chain of blocks or the loop does not step by one.
    """
    if loop_analysis.get_loop_stride(loop) != 1 or loop_analysis.loop_jumps(loop):
        return []
    chain = straight_chain(loop)
    if chain is None:
        return []
    carried = list(dict.fromkeys([*carried_symbols(loop, chain), *carried_scalars(loop, chain)]))
    found = []
    for symbol in carried:
        sliced = step_slice(loop, symbol)
        if sliced is not None and not sliced[0] & (set(carried) - {symbol}):
            found.append(StepSlice(symbol, sliced[0], sliced[1]))
    return found


def finite_state(loop: LoopRegion, steps: list[StepSlice] | None = None) -> FiniteState | None:
    """The finite carried state of ``loop``, or ``None`` when no carried symbol has a step and a table bound."""
    chain = straight_chain(loop)
    shapes = {name: tuple(desc.shape) for name, desc in loop.sdfg.arrays.items()}
    for step in step_slices(loop) if steps is None else steps:
        with canon_stats.timed("z3", loop):
            bound = index_bound(loop, required(chain), step.symbol, shapes)
        if bound is not None:
            return FiniteState(step, bound[0], bound[1])
    return None


def step_dataflow(state: SDFGState, values: frozenset[str]) -> set[nodes.Node]:
    """The nodes of ``state`` that compute one of ``values``: tasklets and copies writing it, and the access nodes
    they read and write."""
    kept: set[nodes.Node] = set()
    for edge in state.edges():
        if edge.data.is_empty() or edge.data.data not in values or not isinstance(edge.dst, nodes.AccessNode):
            continue
        if isinstance(edge.src, (nodes.Tasklet, nodes.AccessNode)):
            kept |= {edge.src, edge.dst} | {inner.src for inner in state.in_edges(edge.src)}
    return kept


def step_sdfg(loop: LoopRegion, step: StepSlice) -> SDFG:
    """A copy of ``loop``'s body that keeps only ``step``: its control flow, the definitions of the step's values,
    and the tables they read. Its symbols are the step's, the loop variable and every size the tables need."""
    sdfg = loop.sdfg
    result = SDFG(f"{loop.label}_step")
    body = copy.deepcopy(loop)
    for block in list(body.nodes()):
        result.add_node(block, is_start_block=block is body.start_block)
    for edge in body.edges():
        result.add_edge(edge.src, edge.dst, edge.data)
    for edge in result.all_interstate_edges():
        for lhs in [lhs for lhs in edge.data.assignments if lhs not in step.values]:
            del edge.data.assignments[lhs]
    for block in result.all_control_flow_blocks():
        if isinstance(block, SDFGState):
            kept = step_dataflow(block, step.values)
            block.remove_nodes_from([node for node in block.nodes() if node not in kept])
    for name in sorted(step.tables):
        desc = copy.deepcopy(sdfg.arrays[name])
        desc.transient = False
        result.add_datadesc(name, desc)
    for name in sorted(step.values & set(sdfg.arrays)):
        result.add_datadesc(name, copy.deepcopy(sdfg.arrays[name]))
    result.reset_cfg_list()
    for name in sorted(result.free_symbols | set(step.values) | {loop.loop_variable}):
        if name in sdfg.symbols and name not in result.symbols:
            result.add_symbol(name, sdfg.symbols[name])
    if loop.loop_variable not in result.symbols:
        result.add_symbol(loop.loop_variable, dtypes.int64)
    return result
