# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The run-time condition under which a scratch buffer is private to an iteration.

An iteration fills ``t[a:b]`` and reads ``t[c:d]``. Without ``a <= c`` and ``d <= b`` it reads what an earlier iteration
left there, and the loop keeps its order. Where the bounds are fixed before the loop, or change only at iterations named
there (``a = first if i == start else 0``), one test ahead of the loop settles all iterations: it asks for the order
once per named iteration and once for the others.
"""

import ast
import itertools
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import sympy
from ordered_set import OrderedSet

from dace import subsets, symbolic
from dace.sdfg import SDFG, nodes
from dace.sdfg.propagation import propagate_memlets_state
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, LoopRegion, is_written
from dace.symbolic import IfExpr
from dace.transformation.interstate import loop_to_map
from dace.transformation.interstate.loop_to_map import MissedRead, Refusal
from dace.transformation.passes.analysis import array_facts, loop_analysis
from dace.transformation.passes.hoist_interstate_assignments import fold_all

if TYPE_CHECKING:
    from dace.transformation.passes.parallelization.parallelize_loops import ProbeSession

#: ``low <= high``, which has to hold wherever the iteration reads.
Order = tuple[Any, Any]


def covered_reads(loop: LoopRegion, session: "ProbeSession") -> tuple[str, frozenset[str]] | None:
    """``(condition, buffers)``: ``loop`` lifts with ``buffers`` private to an iteration, and they are where
    ``condition`` holds. ``None`` if no such condition can be stated ahead of the loop."""
    verdict = session.verdict(loop)
    refusal = verdict.refusal
    if verdict.accepted or refusal is None or refusal.kind is not Refusal.NON_UNIQUE_WRITE:
        return None
    sdfg, states = loop.sdfg, OrderedSet(loop.states())
    if refusal.container not in sdfg.arrays or not sdfg.arrays[refusal.container].transient:
        return None
    probe = session.bind(loop_to_map.LoopLift(), sdfg)
    context = probe.lift_context
    unused, local = loop_to_map.split_loop_containers(sdfg, states, context)
    missed: list[MissedRead] = []
    carried = loop_to_map.carried_local_transients(loop, local, context, probe.symbol_resolver, missed=missed)
    # A buffer lives in the loop alone, and only reads that the stores may cover carry it. The verdict holds the other
    # carried containers against the loop as it does any other
    buffers = frozenset(
        read.name
        for read in missed
        if read.name in carried and all(state in states for state in context.access_states.get(read.name, ()))
    )
    if refusal.container not in buffers:
        return None
    if not session.verdict(loop, private=buffers).accepted:
        return None
    stated = OrderedSet()
    by_value = loop_to_map.fixed_guard_key(loop, context)
    for read in missed:
        if read.name in buffers:
            condition = holding_condition(loop, read, by_value)
            if condition is None:
                return None
            stated.add(condition)
    # Without a trip nothing is read, and the values of the body need not exist
    start, last = loop_analysis.get_init_assignment(loop), loop_analysis.get_loop_end(loop)
    every = " and ".join(f"({condition})" for condition in stated)
    return f"({symbolic.symstr(last)}) < ({symbolic.symstr(start)}) or ({every})", buffers


def memlet_ranges(loop: LoopRegion) -> list[tuple[Any, ...]]:
    """What the memlets of ``loop`` name, edge by edge."""
    return [
        (edge.data.data, edge.data.subset, edge.data.other_subset, edge.data.volume, edge.data.dynamic)
        for state in loop.states()
        for edge in state.edges()
    ]


def prepare(sdfg: SDFG, session: "ProbeSession", among: Callable[[LoopRegion], bool]) -> list[LoopRegion]:
    """Bring the loops of ``sdfg`` that ``among`` admits and a scratch buffer keeps in order to the form
    :func:`covered_reads` reads: a bound that branches assign is one conditional expression, and the maps in the loop
    name what they access of the buffer, which a lift that does not propagate leaves whole. :returns: the loops
    changed."""
    # avoid an import cycle (parallelize_loops reaches this module through the versioning passes)
    from dace.transformation.passes.parallelization.parallelize_loops import candidate_loops

    changed: list[LoopRegion] = []
    visited: list[LoopRegion] = []
    for loop in candidate_loops(sdfg):
        if loop.pinned_by or not among(loop) or any(o in visited for o in loop_analysis.enclosing_loops(loop)):
            continue
        refusal = session.verdict(loop).refusal
        if refusal is None or refusal.kind is not Refusal.NON_UNIQUE_WRITE:
            continue
        desc = loop.sdfg.arrays.get(refusal.container)
        if desc is None or not desc.transient:
            continue
        folded = fold_all(loop)
        whole = subsets.Range.from_array(desc)
        wide = any(
            isinstance(edge.dst, nodes.MapEntry) and edge.data.data == refusal.container and edge.data.subset == whole
            for state in loop.states()
            for edge in state.edges()
        )
        if folded or wide:
            before = memlet_ranges(loop)
            if wide:
                for state in loop.states():
                    propagate_memlets_state(loop.sdfg, state)
            visited.append(loop)
            if folded or memlet_ranges(loop) != before:
                changed.append(loop)
            # Before the verdict of the next loop: the session still holds the blocks a fold removed
            session.forget(loop.sdfg)
    return changed


def holding_condition(loop: LoopRegion, read: MissedRead, by_value: Callable[[str], str | None]) -> str | None:
    """The condition ahead of ``loop`` under which one of the boxes of ``read``, or two that meet, hold it, or no
    iteration makes it: any that do suffice. ``by_value`` writes a name the iteration assigns by its value."""
    if not isinstance(read.subset, subsets.Range):
        return None
    end = [size - 1 for size in loop.sdfg.arrays[read.name].shape]
    choices: OrderedSet[frozenset[str]] = OrderedSet()
    for box, orders in candidates(read.boxes):
        if box.dims() != read.subset.dims() or any(step != 1 for unused, unused_high, step in box.ranges):
            continue
        for (low, high, unused), (first, last, unused_step), size in zip(box.ranges, read.subset.ranges, end):
            # A read stays inside the container
            if not symbolic.provably_le(low, 0, read.facts) and not symbolic.provably_le(low, first, read.facts):
                orders = [*orders, (low, first)]
            if not symbolic.provably_le(size, high, read.facts) and not symbolic.provably_le(last, high, read.facts):
                orders = [*orders, (last, high)]
        stated = [ahead_of_loop(loop, read, order, by_value) for order in orders]
        if None not in stated and "False" not in stated:
            choices.add(frozenset(stated) - {"True"})
    # A choice that asks for more than another adds nothing
    least = [choice for choice in choices if not any(other < choice for other in choices)]
    if not least:
        return None
    met = [f"({' and '.join(f'({order})' for order in sorted(choice)) or 'True'})" for choice in least]
    never, unused_complete = unreached(loop, read, by_value)
    stated_never = [] if never is None else [never]
    # A bound read from an array for every iteration alike is indexed only behind the conditions of the read
    indexed = any(may_overrun(loop.sdfg, order) for choice in least for order in choice)
    return " or ".join([*stated_never, *met] if indexed else [*met, *stated_never])


def may_overrun(sdfg: SDFG, text: str) -> bool:
    """Whether ``text`` indexes an array at a position that may lie outside of it: one that is not a number inside."""
    for node in ast.walk(ast.parse(text, mode="eval")):
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            index = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            for position, size in zip(index, sdfg.arrays[node.value.id].shape):
                number = isinstance(position, ast.Constant) and isinstance(position.value, int)
                if not number or not (symbolic.pystr_to_symbolic(size) > position.value) == True:
                    return True
    return False


def unreached(loop: LoopRegion, read: MissedRead, stated: Callable[[str], str | None]) -> tuple[str | None, bool]:
    """``(test, complete)``: the test that some condition of the ``read`` fails, or ``None`` if none can be stated ahead
    of ``loop``, and whether it tests every condition. ``stated`` writes a condition as it is tested there.

    The test is one conjunction, outer condition first: an inner one may index out of bounds where an outer one fails.
    So one that may index out of bounds is left out unless every condition around it is tested before it, and one of a nested
    SDFG always: the maps and loops around it in there are not among the conditions."""
    around, nested = reaching_conditions(loop, read)
    tested: list[str] = []
    complete = True
    for position, condition in enumerate([*around, *nested]):
        text = None if condition is None else stated(condition)
        if text == "True":
            continue
        ordered_here = complete and position < len(around)
        if text is not None and fixed_ahead(loop, text) and (ordered_here or not may_overrun(loop.sdfg, text)):
            tested.append(text)
        else:
            complete = False
    if not tested:
        return None, complete
    conjunction = tested[0] if len(tested) == 1 else " and ".join(f"({text})" for text in tested)
    return f"not ({conjunction})", complete


def candidates(boxes: list[subsets.Range]) -> list[tuple[subsets.Range, list[Order]]]:
    """``boxes``, and each two that differ along one axis as the box they form where the second starts at most one
    behind the end of the first."""
    found: list[tuple[subsets.Range, list[Order]]] = [(box, []) for box in boxes]
    for first, second in itertools.permutations(boxes, 2):
        if first.dims() != second.dims():
            continue
        apart = [axis for axis, (a, b) in enumerate(zip(first.ranges, second.ranges)) if a != b]
        if len(apart) == 1:
            ranges = list(first.ranges)
            (low, high, step), (start, last, other) = first.ranges[apart[0]], second.ranges[apart[0]]
            if step == 1 and other == 1:
                ranges[apart[0]] = (low, last, 1)
                found.append((subsets.Range(ranges), [(start, high + 1)]))
    return found


def ahead_of_loop(
    loop: LoopRegion, read: MissedRead, order: Order, by_value: Callable[[str], str | None]
) -> str | None:
    """The test ahead of ``loop`` that ``order`` holds in every iteration that reaches ``read``."""
    counter = symbolic.pystr_to_symbolic(loop.loop_variable)
    written = [by_value(symbolic.symstr(side)) for side in order]
    start, last = loop_analysis.get_init_assignment(loop), loop_analysis.get_loop_end(loop)
    if None in (*written, start, last) or loop_analysis.get_loop_stride(loop) != 1:
        return None
    low, high = (symbolic.pystr_to_symbolic(side) for side in written)
    tests = OrderedSet(
        test for side in (low, high) for test in side.atoms(sympy.Eq, sympy.Ne) if counter in test.free_symbols
    )
    named = OrderedSet()
    for test in sorted(tests, key=str):
        value = test.rhs if test.lhs == counter else test.lhs if test.rhs == counter else None
        if value is None or counter in value.free_symbols:
            return None
        named.add(value)
    others = {test: sympy.false if isinstance(test, sympy.Eq) else sympy.true for test in tests}
    clauses = [ordered(low.xreplace(others), high.xreplace(others))]
    # The program indexes a bound only where the read is made. The clause of all other iterations relies on the test
    # that the read is never made, and there may be none beside the named ones. The clause of a named one states its
    # conditions itself
    if may_overrun(loop.sdfg, clauses[0]) and (named or not unreached(loop, read, by_value)[1]):
        return None
    for value in named:
        # The iteration ``value`` may lie outside the loop, or skip the read
        ends = [(value, start), (last, value)]
        skipped = [f"({symbolic.symstr(a)}) < ({symbolic.symstr(b)})" for a, b in ends if a != b]

        def at_iteration(condition: str) -> str | None:
            text = by_value(condition)
            return None if text is None else symbolic.symstr(symbolic.pystr_to_symbolic(text).subs(counter, value))

        never, complete = unreached(loop, read, at_iteration)
        skipped += [] if never is None else [never]
        there = ordered(low.subs(counter, value), high.subs(counter, value))
        if not complete and may_overrun(loop.sdfg, there):
            return None
        clauses.append("True" if there == "True" else " or ".join([*skipped, there]))
    clauses = [clause for clause in dict.fromkeys(clauses) if clause != "True"]
    if not all(fixed_ahead(loop, clause) for clause in clauses):
        return None
    if len(clauses) == 1:
        return clauses[0]
    return " and ".join(f"({clause})" for clause in clauses) or "True"


def ordered(low: sympy.Expr, high: sympy.Expr) -> str:
    """``low <= high`` as text, a choice of values written as a choice of tests."""
    choice = next(iter(sorted((*low.atoms(IfExpr), *high.atoms(IfExpr)), key=lambda c: (-len(str(c)), str(c)))), None)
    if choice is None:
        gap = symbolic.simplify(high - low)
        if gap.is_number:
            return str(bool(gap >= 0))
        return f"({symbolic.symstr(low)} <= {symbolic.symstr(high)})"
    test, first, second = choice.args
    met, unmet = (ordered(low.xreplace({choice: value}), high.xreplace({choice: value})) for value in (first, second))
    if test in (sympy.true, sympy.false) or met == unmet:
        return met if test != sympy.false else unmet
    text = symbolic.symstr(test)
    arms = [f"({text})" if met == "True" else f"(({text}) and {met})"] if met != "False" else []
    arms += [f"not ({text})" if unmet == "True" else f"(not ({text}) and {unmet})"] if unmet != "False" else []
    return f"({' or '.join(arms)})"


def reaching_conditions(loop: LoopRegion, read: MissedRead) -> tuple[list[str | None], list[str]]:
    """Conditions that hold wherever ``loop`` makes the ``read``: those of the branches around its state and that the
    loops around it run, outermost first, and those a nested SDFG tests before it. ``None`` stands for a loop that no
    condition describes."""
    around: list[str | None] = []
    block: ControlFlowBlock = read.state
    while block is not loop:
        parent = block.parent_graph
        if isinstance(parent, ConditionalBlock):
            level: list[str | None] = []
            for condition, branch in parent.branches:
                if branch is block:
                    level += [] if condition is None else [condition.as_string]
                    break
                level.append(f"not ({condition.as_string})")
            around = level + around
        elif isinstance(parent, LoopRegion) and parent is not loop:
            around = [runs(parent), *around]
        block = parent
    return around, sorted(loop_to_map.nested_guards(read.state, [read.edge], write=False))


def runs(loop: LoopRegion) -> str | None:
    """The condition that ``loop`` makes a trip."""
    start, last = loop_analysis.get_init_assignment(loop), loop_analysis.get_loop_end(loop)
    stride = loop_analysis.get_loop_stride(loop)
    if start is None or last is None or stride is None or not (stride.is_positive or stride.is_negative):
        return None
    low, high = (start, last) if stride.is_positive else (last, start)
    return f"({symbolic.symstr(low)}) <= ({symbolic.symstr(high)})"


def fixed_ahead(loop: LoopRegion, text: str) -> bool:
    """Whether every name in ``text`` has its value ahead of ``loop``, and ``loop`` does not change it."""
    expr = symbolic.pystr_to_symbolic(text)
    names = {str(free) for free in expr.free_symbols} | symbolic.arrays(expr)
    changed = {loop.loop_variable} | array_facts.assigned_in(loop).keys()
    changed |= {inner.loop_variable for inner in loop.all_control_flow_regions() if isinstance(inner, LoopRegion)}
    changed |= {node.data for state in loop.states() for node in state.data_nodes() if is_written(state, node)}
    return not names & changed and all(name in loop.sdfg.symbols or name in loop.sdfg.arrays for name in names)
