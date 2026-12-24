# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The run-time condition under which a scratch buffer is private to an iteration.

An iteration fills ``t[a:b]`` and reads ``t[c:d]``. Without ``a <= c`` and ``d <= b`` it reads what an earlier iteration
left there, and the loop keeps its order. Where the bounds are fixed before the loop, or change only at iterations named
there (``a = first if i == start else 0``), one test ahead of the loop settles all iterations: it asks for the order
once per named iteration and once for the others.
"""

import itertools
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import sympy
from ordered_set import OrderedSet

from dace import subsets, symbolic
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, LoopRegion, is_written
from dace.symbolic import IfExpr
from dace.transformation.interstate import loop_to_map
from dace.transformation.interstate.loop_to_map import MissedRead, Refusal
from dace.transformation.passes.analysis import array_facts, loop_analysis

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
    # Every carried buffer has to be one of reads that the stores may cover, and live in the loop alone
    if refusal.container not in carried or carried - {read.name for read in missed}:
        return None
    if any(state not in states for name in carried for state in context.access_states.get(name, ())):
        return None
    buffers = frozenset(carried)
    if not session.verdict(loop, private=buffers).accepted:
        return None
    stated = OrderedSet()
    by_value = loop_to_map.fixed_guard_key(loop, context)
    for read in missed:
        if read.name in carried:
            condition = holding_condition(loop, read, by_value)
            if condition is None:
                return None
            stated.add(condition)
    # Without a trip nothing is read, and the values of the body need not exist
    start, last = loop_analysis.get_init_assignment(loop), loop_analysis.get_loop_end(loop)
    every = " and ".join(f"({condition})" for condition in stated)
    return f"({symbolic.symstr(last)}) < ({symbolic.symstr(start)}) or ({every})", buffers


def holding_condition(loop: LoopRegion, read: MissedRead, by_value: Callable[[str], str | None]) -> str | None:
    """The condition ahead of ``loop`` under which one of the boxes of ``read``, or two that meet, hold it: any that do
    suffice. ``by_value`` writes a name the iteration assigns by its value."""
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
    return " or ".join(f"({' and '.join(sorted(choice)) or 'True'})" for choice in least) or None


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
    for value in named:
        # The iteration ``value`` may lie outside the loop, or skip the read
        ends = [(value, start), (last, value)]
        skipped = [f"({symbolic.symstr(a)}) < ({symbolic.symstr(b)})" for a, b in ends if a != b]
        for condition in reaching_conditions(loop, read):
            text = by_value(condition)
            if text is not None:
                at_value = symbolic.pystr_to_symbolic(text).subs(counter, value)
                if at_value != sympy.true and fixed_ahead(loop, symbolic.symstr(at_value)):
                    skipped.append(f"not ({symbolic.symstr(at_value)})")
        there = ordered(low.subs(counter, value), high.subs(counter, value))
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


def reaching_conditions(loop: LoopRegion, read: MissedRead) -> list[str]:
    """Conditions that hold wherever ``loop`` makes the ``read``: those of the branches around its state, and those a
    nested SDFG tests before it."""
    found = sorted(loop_to_map.nested_guards(read.state, [read.edge], write=False))
    block: ControlFlowBlock = read.state
    while block is not loop:
        parent = block.parent_graph
        if isinstance(parent, ConditionalBlock):
            for condition, branch in parent.branches:
                if branch is block:
                    found += [] if condition is None else [condition.as_string]
                    break
                found.append(f"not ({condition.as_string})")
        block = parent
    return found


def fixed_ahead(loop: LoopRegion, text: str) -> bool:
    """Whether every name in ``text`` has its value ahead of ``loop``, and ``loop`` does not change it."""
    expr = symbolic.pystr_to_symbolic(text)
    names = {str(free) for free in expr.free_symbols} | symbolic.arrays(expr)
    changed = {loop.loop_variable} | array_facts.assigned_in(loop).keys()
    changed |= {inner.loop_variable for inner in loop.all_control_flow_regions() if isinstance(inner, LoopRegion)}
    changed |= {node.data for state in loop.states() for node in state.data_nodes() if is_written(state, node)}
    return not names & changed and all(name in loop.sdfg.symbols or name in loop.sdfg.arrays for name in names)
