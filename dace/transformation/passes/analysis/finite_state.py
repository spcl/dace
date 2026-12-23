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
for every value of the program's other symbols, and the tightest of these bounds is the range. The in-bounds
precondition is the program's own: a run that reads out of bounds has no defined result to preserve. It says nothing
about the state after the last iteration, nor about the end states of start states the program never reaches.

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

from dace import SDFG, dtypes, subsets, symbolic
from dace.memlet import Memlet
from dace.optionals import required
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    ConditionalBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    SDFGState,
)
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


def assignments_in(region: AbstractControlFlowRegion) -> list[tuple[str, str]]:
    """Every interstate assignment anywhere in ``region``."""
    return [(lhs, rhs) for edge in region.all_interstate_edges() for lhs, rhs in edge.data.assignments.items()]


def assigns(block: ControlFlowBlock, symbol: str) -> bool:
    """Whether ``block`` assigns ``symbol``, on an edge inside it or through its dataflow."""
    if isinstance(block, SDFGState):
        return any(lhs == symbol for lhs, reads in state_definitions(block))
    return isinstance(block, AbstractControlFlowRegion) and any(lhs == symbol for lhs, reads in definitions(block))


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


def replayed(state: SDFGState, edge: MultiConnectorEdge[Memlet]) -> bool:
    """Whether :func:`step_dataflow` can run the write ``edge`` alone: a plain store of a tasklet or a copy outside
    every map. A WCR store also reads its target."""
    return (
        isinstance(edge.src, (nodes.Tasklet, nodes.AccessNode))
        and edge.data.wcr is None
        and state.entry_node(edge.src) is None
    )


def state_writes(state: SDFGState) -> list[MultiConnectorEdge[Memlet]]:
    """The edges that write a container of ``state``."""
    return [edge for node in state.data_nodes() for edge in state.in_edges(node) if not edge.data.is_empty()]


def state_definitions(state: SDFGState) -> list[tuple[str, set[str]]]:
    """Every container ``state`` writes with the names the write reads, the symbols of its indices included."""
    found = []
    for edge in state_writes(state):
        reads = set(map(str, edge.data.free_symbols))
        if isinstance(edge.src, nodes.AccessNode):
            reads.add(edge.src.data)
        elif isinstance(edge.src, nodes.Tasklet):
            reads |= set(edge.src.free_symbols)
            for read in state.in_edges(edge.src):
                if not read.data.is_empty():
                    reads |= {read.data.data, *map(str, read.data.free_symbols)}
        found.append((edge.dst.data, reads))
    return found


def definitions(region: AbstractControlFlowRegion) -> list[tuple[str, set[str]]]:
    """Every value ``region`` defines with the names it reads: interstate assignments and dataflow writes."""
    found = [(lhs, names(rhs)) for lhs, rhs in assignments_in(region)]
    for state in (block for block in region.all_control_flow_blocks() if isinstance(block, SDFGState)):
        found += state_definitions(state)
    return found


def defines(region: AbstractControlFlowRegion, needed: set[str]) -> bool:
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
    writes or on a write :func:`replayed` refuses, which the step could not recompute alone."""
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
    for state in loop.all_control_flow_blocks():
        if isinstance(state, SDFGState) and any(
            edge.dst.data in needed and not replayed(state, edge) for edge in state_writes(state)
        ):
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
    z3 = required(smt_dependence.z3)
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


@dataclass(frozen=True, slots=True)
class TableRead:
    """A read of ``table`` at ``index``, which is the state plus ``offset``, in a dimension of size ``extent``."""

    table: str
    index: str
    offset: sympy.Basic
    extent: sympy.Basic


def state_index_read(table: str, index: str, extent: sympy.Basic, symbol: str) -> TableRead | None:
    """The read of ``table`` at ``index`` when that is ``symbol`` plus an offset, else ``None``."""
    offset = unit_offset(index, symbol) if symbol in names(index) else None
    return None if offset is None else TableRead(table, index, offset, extent)


def table_reads(text: str, symbol: str, shapes: dict[str, tuple[Any, ...]]) -> list[TableRead]:
    """Each table read in ``text`` that is indexed by ``symbol`` plus an offset."""
    found = [
        state_index_read(read.array, index, extent, symbol)
        for read in subscripts(text)
        if len(read.indices) == len(shapes.get(read.array, ()))
        for index, extent in zip(read.indices, shapes[read.array])
    ]
    return [read for read in found if read is not None]


def state_table_reads(state: SDFGState, symbol: str, shapes: dict[str, tuple[Any, ...]]) -> list[TableRead]:
    """Each element ``state`` reads on every run, by a tasklet or a copy, at ``symbol`` plus an offset. A read into a
    map, a nested SDFG or a dynamic memlet may not happen, so it bounds nothing."""
    found = []
    for edge in state.edges():
        if not isinstance(edge.src, nodes.AccessNode) or not isinstance(edge.dst, (nodes.Tasklet, nodes.AccessNode)):
            continue
        if edge.data.is_empty() or edge.data.dynamic or state.entry_node(edge.src) is not None:
            continue
        subset = edge.data.get_src_subset(edge, state)
        shape = shapes.get(edge.src.data, ())
        if not isinstance(subset, subsets.Range) or len(subset.ranges) != len(shape):
            continue
        found += [
            state_index_read(edge.src.data, symbolic.symstr(low, cpp_mode=False), extent, symbol)
            for (low, high, _), extent in zip(subset.ranges, shape)
            if low == high
        ]
    return [read for read in found if read is not None]


def lies_within(inner: tuple[sympy.Basic, sympy.Basic], outer: tuple[sympy.Basic, sympy.Basic]) -> bool:
    """z3: the non-empty range ``inner`` of ``(base, count)`` lies in the range ``outer``."""
    if inner == outer:
        return True
    cache: dict[str, Any] = {}
    arrays: dict[str, Any] = {}
    terms = [smt_dependence._sympy_to_z3(sympy.sympify(part), cache, arrays) for part in (*inner, *outer)]
    if any(term is None for term in terms):
        return False
    low, size, outer_low, outer_size = terms
    inside = required(smt_dependence.z3).And(outer_low <= low, low + size <= outer_low + outer_size)
    return smt_dependence.prove_unsat(size > 0, inside) is True


def tightest(bounds: list[tuple[sympy.Basic, sympy.Basic]]) -> tuple[sympy.Basic, sympy.Basic] | None:
    """The one of ``bounds`` proven to lie within all of them."""
    return next((inner for inner in bounds if all(lies_within(inner, outer) for outer in bounds)), None)


def index_bound(
    loop: LoopRegion, chain: list[ControlFlowBlock], step: StepSlice, shapes: dict[str, tuple[Any, ...]]
) -> tuple[sympy.Basic, sympy.Basic] | None:
    """``(base, count)`` from the reads that index a table with the state on the body's straight-line prefix, before
    anything assigns the state. A read under a short-circuit ``if`` counts with a read on the path where its
    condition fails, which skips the ``while`` loop after it (:func:`short_circuit_guard`).

    The scan runs the step from every state of the range, so the range must fit every table the step reads there."""
    symbol = step.symbol
    guard: str | None = None
    guarded: list[TableRead] = []
    skipped: ControlFlowBlock | None = None
    varying = {lhs for lhs, reads in definitions(loop)} | {
        region.loop_variable
        for region in loop.all_control_flow_regions()
        if isinstance(region, LoopRegion) and region.loop_variable
    }
    of_step: list[tuple[sympy.Basic, sympy.Basic]] = []
    of_others: list[tuple[sympy.Basic, sympy.Basic]] = []

    def add_bounds(reads: list[TableRead]) -> None:
        for read in reads:
            named = {str(name) for name in read.offset.free_symbols}
            if named & (varying | shapes.keys()) or symbolic.arrays(read.offset):
                continue  # the range is one for the whole loop
            low, extent = -read.offset, read.extent
            tables = {read.table}
            if guard is None:
                proven = proves_range(read.index, extent, symbol, low, extent)
            else:
                partner = next((r for r in guarded if (r.offset, r.extent) == (read.offset, extent)), None)
                proven = partner is not None and proves_range(
                    partner.index, extent, symbol, low, extent, guard, read.index
                )
                tables |= {partner.table} if partner is not None else set()
            if proven:
                (of_step if tables & step.tables else of_others).append((low, extent))

    for position, block in enumerate(chain):
        follower = chain[position + 1] if position + 1 < len(chain) else None
        found = short_circuit_guard(loop, block, follower) if guard is None else None
        if found is not None:
            assert isinstance(block, ConditionalBlock)
            branch = block.branches[0][1]
            if assigns(branch, symbol):
                break
            guard, skipped = found, follower
            # A read under a further condition of the branch may not happen
            guarded = [
                read
                for inner in straight_chain(branch) or []
                for read in [
                    *(state_table_reads(inner, symbol, shapes) if isinstance(inner, SDFGState) else ()),
                    *(r for _, rhs in chain_edge_assignments(branch, inner) for r in table_reads(rhs, symbol, shapes)),
                ]
            ]
        elif block is not skipped and assigns(block, symbol):
            break
        if isinstance(block, SDFGState):
            add_bounds(state_table_reads(block, symbol, shapes))
        edges = chain_edge_assignments(loop, block)
        for lhs, rhs in edges:
            add_bounds(table_reads(rhs, symbol, shapes))
            if lhs == symbol:
                break
        if any(lhs == symbol for lhs, rhs in edges):
            break
    if of_step:
        bound = tightest(of_step)
        return bound if bound is None else tightest([bound, *of_others]) or bound
    return tightest(of_others) or (of_others[0] if of_others else None)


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


def scalars_named(block: ControlFlowBlock, text: str) -> set[str]:
    """The scalar containers ``text``, code of ``block``, reads."""
    arrays = block.sdfg.arrays
    return {name for name in names(text) if name in arrays and scalar_like(arrays[name])}


def block_io(block: ControlFlowBlock) -> tuple[set[str], set[str]]:
    """``(reads from outside, definitely written)`` scalar containers of one control-flow block."""
    if isinstance(block, SDFGState):
        return state_io(block)
    reads: set[str] = set()
    if isinstance(block, ConditionalBlock):
        for condition, _ in block.branches:
            if condition is not None:
                reads |= scalars_named(block, condition.as_string)
        branches = [region_io(branch) for _, branch in block.branches]
        exhaustive = any(condition is None for condition, _ in block.branches)
        written = set.intersection(*(writes for _, writes in branches)) if exhaustive else set()
        return reads.union(*(exposed for exposed, _ in branches)), written
    if isinstance(block, LoopRegion):
        for code in (block.init_statement, block.loop_condition, block.update_statement):
            reads |= scalars_named(block, code.as_string) if code is not None else set()
        return reads | region_io(block)[0], set()  # it may run no iteration
    if isinstance(block, ControlFlowRegion):
        return region_io(block)
    return set(), set()


def region_io(region: ControlFlowRegion) -> tuple[set[str], set[str]]:
    """``(reads from outside, definitely written)`` scalar containers of ``region``, edges included. Blocks that do not
    run one after the other write nothing definitely."""
    chain = straight_chain(region)
    exposed: set[str] = set()
    written: set[str] = set()
    for block in region.nodes() if chain is None else chain:
        reads, writes = block_io(block)
        exposed |= reads - written
        written |= writes if chain is not None else set()
        for edge in region.out_edges(block):
            code = [edge.data.condition.as_string, *edge.data.assignments.values()]
            exposed |= set().union(*(scalars_named(region, text) for text in code)) - written
    return exposed, written


def carried_scalars(loop: LoopRegion) -> list[str]:
    """The scalar containers the body reads from an earlier iteration and writes itself, in name order."""
    exposed, _ = region_io(loop)
    written = {lhs for lhs, _ in definitions(loop)}
    return sorted(exposed & written)


def step_slices(loop: LoopRegion) -> list[StepSlice]:
    """Every carried symbol or scalar of ``loop`` whose step reads no other carried value, with that step.

    Empty when the body is not a straight chain of blocks or the loop does not step by one.
    """
    if loop_analysis.get_loop_stride(loop) != 1 or loop_analysis.loop_jumps(loop):
        return []
    chain = straight_chain(loop)
    if chain is None:
        return []
    carried = list(dict.fromkeys([*carried_symbols(loop, chain), *carried_scalars(loop)]))
    found = []
    for symbol in carried:
        sliced = step_slice(loop, symbol)
        if sliced is not None and not sliced[0] & (set(carried) - {symbol}):
            found.append(StepSlice(symbol, sliced[0], sliced[1]))
    return found


def finite_state(loop: LoopRegion, steps: list[StepSlice] | None = None) -> FiniteState | None:
    """The finite carried state of ``loop``, or ``None`` when no carried symbol has a step and a table bound."""
    if not smt_dependence.has_z3():
        return None
    chain = straight_chain(loop)
    shapes = {name: tuple(desc.shape) for name, desc in loop.sdfg.arrays.items()}
    for step in step_slices(loop) if steps is None else steps:
        if step.symbol in shapes:
            continue  # the scan enumerates a symbol: an index is structural, so promotion makes it one
        with canon_stats.timed("z3", loop):
            bound = index_bound(loop, required(chain), step, shapes)
        if bound is not None:
            return FiniteState(step, bound[0], bound[1])
    return None


def transition_table(loop: LoopRegion, found: FiniteState) -> tuple[str, int] | None:
    """The table and its dimension when the whole step is ``state = table[..., state - base, ...]``, every other index
    free of the state: each column along the dimension is then the function one input applies to the states."""
    symbol = found.step.symbol
    values: dict[str, str] = {}
    for block in required(straight_chain(loop)):
        if isinstance(block, SDFGState):
            for edge in state_writes(block):
                if edge.dst.data in found.step.values:
                    return None  # a value computed in dataflow: only interstate steps are read here
        elif isinstance(block, AbstractControlFlowRegion) and defines(block, set(found.step.values)):
            return None  # control flow decides the next state
        for lhs, rhs in chain_edge_assignments(loop, block):
            if lhs in values and lhs in found.step.values:
                return None
            values[lhs] = rhs
    step = values.get(symbol, "")
    while step in values and step != symbol:
        step = values[step]
    reads = subscripts(step)
    if not reads or step.replace(" ", "") != f"{reads[0].array}[{','.join(reads[0].indices)}]".replace(" ", ""):
        return None
    reaching = set(reads[0].indices)
    at = [dim for dim, index in enumerate(reads[0].indices) if symbol in names(index)]
    if len(at) != 1 or reads[0].array not in found.step.tables:
        return None
    offset = unit_offset(reads[0].indices[at[0]], symbol)
    if offset is None or sympy.simplify(offset + found.base) != 0:
        return None
    # the other indices, through the symbols they read
    work = [name for index in reaching - {reads[0].indices[at[0]]} for name in names(index)]
    seen: set[str] = set()
    while work:
        name = work.pop()
        if name == symbol:
            return None
        if name not in seen:
            seen.add(name)
            work += names(values[name]) if name in values else []
    return reads[0].array, at[0]


def step_dataflow(state: SDFGState, values: frozenset[str]) -> set[nodes.Node]:
    """The nodes of ``state`` that compute one of ``values``: tasklets and copies writing it, and the access nodes
    they read and write."""
    kept: set[nodes.Node] = set()
    for edge in state.edges():
        if edge.data.is_empty() or not isinstance(edge.dst, nodes.AccessNode) or edge.dst.data not in values:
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
