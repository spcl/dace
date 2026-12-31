# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Closed-form substitution for simple induction-variable loops."""

import ast
import copy
import functools
from collections.abc import Callable, Container, Iterable
from typing import Any, NamedTuple

import numpy as np
import sympy
from ordered_set import OrderedSet

from dace import SDFG, data, dtypes, graphlib, nodes, properties, subsets, symbolic
from dace import memlet as mm
from dace.frontend.python import astutils
from dace.optionals import required
from dace.sdfg import SDFGState
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import Edge, MultiConnectorEdge
from dace.sdfg.sdfg import InterstateEdge, memoize_facts
from dace.sdfg.state import (
    ConditionalBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    SymbolResolver,
    is_written,
)
from dace.sdfg.tasklet_utils import tasklet_assignment
from dace.sdfg.utils import value_edges
from dace.symbolic import as_basic, as_expr
from dace.transformation import pass_pipeline as ppl
from dace.transformation.interstate.loop_peeling import LoopPeeling, peeled_sizes
from dace.transformation.passes import parse_or_none
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.analysis.recurrence import split_linear_in_carry
from dace.transformation.passes.canonicalize.normalization.normalize_negative_stride import read_after_loop
from dace.transformation.passes.loop_fission import linear_blocks
from dace.transformation.passes.loop_to_reduce import (
    chase_forward_to_accum,
    constant_element_count,
    data_in_edges,
    subset_uses_symbol,
)
from dace.transformation.passes.parallelization_prep import constant_trip_count, unique_block_label

#: Builtin names the closed-form expression may mention; it is spliced verbatim into a tasklet body.
SPLICEABLE_BUILTINS = OrderedSet(["True", "False", "None", "abs", "min", "max", "int", "float"])

#: AST binop type -> closed-form template ``(init, c, n) -> str``.
CLOSED_FORM: dict[type[ast.operator], Callable[[str, str, str], str]] = {
    ast.Add: lambda init, c, n: f"(({init}) + ({c}) * ({n}))",
    ast.Mult: lambda init, c, n: f"(({init}) * (({c}) ** ({n})))",
}


class _UnwrapTypecasts(ast.NodeTransformer):
    """Strip frontend ``dace.<type>(x)`` casts to their argument."""

    TYPECAST_NAMES: OrderedSet[str] = OrderedSet(dtypes.TYPECLASS_STRINGS)

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        # Match ``dace.<typeclass>(x)``: ``func`` is Attribute(value=Name('dace'), attr=typeclass)
        if (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "dace"
            and node.func.attr in self.TYPECAST_NAMES
            and len(node.args) == 1
            and not node.keywords
        ):
            return node.args[0]
        return node


class FreeSymbolNames(Container[str]):
    """``sdfg.free_symbols``, collected when the first name is looked up. Valid until the SDFG changes."""

    def __init__(self, sdfg: SDFG) -> None:
        self.sdfg = sdfg

    @functools.cached_property
    def names(self) -> set[str]:
        return self.sdfg.free_symbols

    def __contains__(self, name: object) -> bool:
        return name in self.names


@properties.make_properties
class ClosedFormSubstitution(ppl.Pass):
    """Replace data recurrences with closed forms; interstate symbols use sibling helpers, rotations stay in LoopCarriedRotationSubstitution."""

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.Nodes | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & ppl.Modifies.CFG)

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        # Fixed point: substituting a primary IV frees the symbols derived from it.
        count = 0
        for _round in range(1000):
            progressed = False
            # One walk per SDFG and round, and only if a name is not in the symbol table
            free_symbols_of: dict[int, FreeSymbolNames] = {}
            # The graph stands from here to the rewrite that ends the scan, so each SDFG's facts are derived once
            with memoize_facts(sdfg):
                for node, _parent in list(sdfg.all_nodes_recursive()):
                    if not isinstance(node, LoopRegion):
                        continue
                    # An early exit makes the trip count data-dependent.
                    if loop_analysis.loop_jumps(node):
                        continue
                    owner = node.sdfg
                    if id(owner) not in free_symbols_of:
                        free_symbols_of[id(owner)] = FreeSymbolNames(owner)
                    owner_free_symbols = free_symbols_of[id(owner)]
                    region = node.parent_graph
                    if (
                        _try_substitute(region, node, owner, owner_free_symbols)
                        or try_substitute_use_site_iv(region, node, owner, owner_free_symbols)
                        or merge_split_increments(node, owner, owner_free_symbols)
                        or merge_ssa_increments(node, owner, owner_free_symbols)
                        or _try_substitute_iedge_iv(region, node, owner, owner_free_symbols)
                        or _try_substitute_derived_symbol(region, node, owner, owner_free_symbols)
                        or _hoist_branch_uniform_iv(node, owner, owner_free_symbols)
                        or sink_chained_iv_update(node, owner)
                    ):
                        count += 1
                        progressed = True
                        break  # SDFG mutated -> restart the scan on fresh node list
            if not progressed:
                break
        return count or None


def sink_chained_iv_update(loop: LoopRegion, sdfg: SDFG) -> bool:
    """Move a chained counter update to the loop bottom."""
    order = linear_blocks(loop, allow_assignments=True) if loop.loop_variable else None
    if order is None:
        return False
    chain = [loop.out_edges(block)[0] for block in order[:-1]]
    writers: dict[str, int] = {}
    # Those of nested blocks too: a counter a branch resets is no chain of bumps
    for edge in loop.all_interstate_edges():
        for name in edge.data.assignments:
            writers[name] = writers.get(name, 0) + 1
    for position, edge in enumerate(chain):
        step = straddled_counter_step(loop, sdfg, chain, position, writers)
        if step is not None:
            move_update_to_bottom(loop, order, chain, position, step)
            return True
    return False


def straddled_counter_step(
    loop: LoopRegion, sdfg: SDFG, chain: list[Edge[InterstateEdge]], position: int, writers: dict[str, int]
) -> symbolic.SymbolicType | None:
    """Constant step of a straddled counter edge, if reads straddle it."""
    edge = chain[position]
    if len(edge.data.assignments) != 1:
        return None
    ((name, rhs),) = edge.data.assignments.items()
    if name not in sdfg.symbols or writers[name] != 1 or _symbol_updated_in_other_loop(loop, name):
        return None
    resolved = symbolic.pystr_to_symbolic(rhs)
    if not isinstance(resolved, sympy.Expr):
        return None  # a comparison or a boolean: a guard, not a counter
    temps = {
        symbolic.pystr_to_symbolic(lhs): symbolic.pystr_to_symbolic(value)
        for earlier in chain[:position]
        for lhs, value in earlier.data.assignments.items()
        if writers[lhs] == 1 and lhs in sdfg.symbols
    }
    # A temporary holding a comparison (``t = x < y``) is a flag, not part of an arithmetic step
    temps = {lhs: value for lhs, value in temps.items() if isinstance(value, sympy.Expr)}
    for _depth in range(len(temps)):
        resolved = resolved.subs(temps)
    step = symbolic.simplify(resolved - symbolic.pystr_to_symbolic(name))
    if not as_basic(step).is_number or step == 0 or _consistent_use_side(loop, edge, name) is not None:
        return None
    return step


def move_update_to_bottom(
    loop: LoopRegion,
    order: list[ControlFlowBlock],
    chain: list[Edge[InterstateEdge]],
    position: int,
    step: symbolic.SymbolicType,
) -> None:
    """Drop a counter update mid-body; later blocks read k+step, bottom bumps k."""
    edge = chain[position]
    (name,) = edge.data.assignments
    bumped = f"({name} + {symbolic.symstr(step)})"
    edge.data.assignments = {}
    for later in chain[position + 1 :]:
        later.data.replace_dict({name: bumped}, replace_keys=False)
    for block in order[position + 1 :]:
        block.replace_dict({name: bumped})
    bottom = loop.add_state(f"{loop.label}_iv_bottom")
    loop.add_edge(order[-1], bottom, InterstateEdge(assignments={name: bumped}))


def merge_ssa_increments(loop: LoopRegion, sdfg: SDFG, sdfg_free_symbols: Container[str]) -> bool:
    """Collapse a cycle of SSA-versioned increments into one counter update on the carried base name."""
    if not loop.loop_variable:
        return False
    order = linear_blocks(loop, allow_assignments=True)
    if order is None or len(order) < 2:
        return False
    edges: list[Edge[InterstateEdge]] = []
    for block in order[:-1]:
        outs = loop.out_edges(block)
        if len(outs) != 1:
            return False
        edges.append(outs[0])
    occurrences: dict[str, list[tuple[int, Edge[InterstateEdge], str]]] = {}
    for position, edge in enumerate(edges):
        for lhs, rhs in (edge.data.assignments or {}).items():
            occurrences.setdefault(lhs.strip(), []).append((position, edge, rhs.strip()))
    assigned = set(occurrences)
    single = {
        name: found[0]
        for name, found in occurrences.items()
        if len(found) == 1
        and name in sdfg.symbols
        and name != loop.loop_variable
        and name not in loop_analysis.loop_header_names(loop)
    }
    if len(single) < 2:
        return False
    predecessor: dict[str, tuple[str, sympy.Basic]] = {}
    for name, (position, edge, rhs) in single.items():
        expr = parse_or_none.parse_or_none(rhs)
        if not isinstance(expr, sympy.Expr):
            continue
        matches = []
        for other in single:
            if other == name:
                continue
            delta = symbolic.simplify(expr - symbolic.pystr_to_symbolic(other))
            if not isinstance(delta, sympy.Expr) or any(str(sym) in assigned for sym in as_basic(delta).free_symbols):
                continue
            matches.append((other, delta))
        if len(matches) == 1:
            predecessor[name] = matches[0]
    for start in sorted(single, key=lambda name: single[name][0]):
        cycle: list[str] = []
        current = start
        seen: set[str] = set()
        while current in predecessor and current not in seen:
            seen.add(current)
            cycle.append(current)
            current = predecessor[current][0]
        if current != start or len(cycle) < 2:
            continue
        chronological = sorted(cycle, key=lambda name: single[name][0])
        if len({single[name][0] for name in chronological}) != len(chronological):
            continue
        base = chronological[-1]
        if any(
            predecessor[name][0] != (chronological[index - 1] if index else base)
            for index, name in enumerate(chronological)
        ):
            continue
        deltas = [predecessor[name][1] for name in chronological]
        total = symbolic.simplify(sympy.Add(*deltas))
        base_position, base_edge, _ = single[base]
        after = order[base_position + 1 :]
        intermediates = chronological[:-1]
        if any(str(name) in {str(sym) for sym in block.free_symbols} for name in intermediates for block in after):
            continue
        # An intermediate read at or before its own assignment sees the previous iteration's value, and one read
        # after the loop sees its last value: the rewrite to base + offset changes both.
        if any(
            str(name) in {str(sym) for sym in block.free_symbols}
            for name in intermediates
            for block in order[: single[name][0] + 1]
        ):
            continue
        if loop_analysis.read_outside(sdfg, loop, set(intermediates), set()):
            continue
        cycle = set(chronological)
        stray = [
            str(rhs)
            for edge in loop.all_interstate_edges()
            for lhs, rhs in (edge.data.assignments or {}).items()
            if lhs.strip() not in cycle
        ] + [str(edge.data.condition.as_string) for edge in loop.all_interstate_edges()]
        stray_names = {node.id for text in stray for node in ast.walk(ast.parse(text)) if isinstance(node, ast.Name)}
        if any(name in stray_names for name in intermediates):
            continue
        if any(
            name in {node.id for node in ast.walk(ast.parse(code.as_string)) if isinstance(node, ast.Name)}
            for name in intermediates
            for region in loop.all_control_flow_regions(recursive=True)
            for code in region.get_meta_codeblocks()
        ):
            continue
        step_names = {str(sym) for sym in as_basic(total).free_symbols} - {loop.loop_variable}
        if step_names and not step_is_loop_invariant(step_names, loop, sdfg, sdfg_free_symbols):
            continue
        if edge_step(base, f"{base} + ({symbolic.symstr(total)})", base_edge, loop, sdfg, sdfg_free_symbols) is None:
            continue
        running: sympy.Basic = sympy.Integer(0)
        repl: dict[str, str] = {}
        for name, delta in zip(chronological[:-1], deltas):
            running = symbolic.simplify(running + delta)
            repl[name] = f"({symbolic.symstr(symbolic.simplify(symbolic.pystr_to_symbolic(base) + running))})"
        for name in chronological:
            _, edge, _ = single[name]
            (edge.data.assignments or {}).pop(name, None)
        if repl:
            loop.replace_dict(repl)
        base_edge.data.assignments[base] = f"{base} + ({symbolic.symstr(total)})"
        return True
    return False


def merge_split_increments(loop: LoopRegion, sdfg: SDFG, sdfg_free_symbols: Container[str]) -> bool:
    """Fold two bumps of one counter into the second; one writer per counter for edge-IV matching."""
    if not loop.loop_variable:
        return False
    order = linear_blocks(loop, allow_assignments=True)
    if order is None:
        return False
    chain = [loop.out_edges(block)[0] for block in order[:-1]]
    header = loop_analysis.loop_header_names(loop)
    for name in sdfg.symbols:
        positions = [position for position, edge in enumerate(chain) if name in edge.data.assignments]
        if len(positions) < 2 or name in header or _symbol_updated_in_other_loop(loop, name):
            continue
        nested = [edge for edge in loop.all_interstate_edges() if name in edge.data.assignments]
        if len(nested) != len(positions):
            continue  # a bump inside a nested region
        first, second = chain[positions[0]], chain[positions[1]]
        steps = [
            edge_step(name, edge.data.assignments[name], edge, loop, sdfg, sdfg_free_symbols)
            for edge in (first, second)
        ]
        if any(step is None for step in steps):
            continue
        bumped = f"({name} + {symbolic.symstr(steps[0])})"
        del first.data.assignments[name]
        for later in chain[positions[0] + 1 : positions[1] + 1]:
            later.data.replace_dict({name: bumped}, replace_keys=False)
        for block in order[positions[0] + 1 : positions[1] + 1]:
            block.replace_dict({name: bumped})
        return True
    return False


def _try_substitute(parent: ControlFlowRegion, loop: LoopRegion, sdfg: SDFG, sdfg_free_symbols: Container[str]) -> bool:
    """Replace a matching loop with its closed form."""
    info = _extract_iv(loop, sdfg, sdfg_free_symbols)
    if info is None:
        return False
    accum, accum_subset, op_type, const_val, trip_count = info

    # Seed read stays wired through the tasklet's ``__in`` connector.
    closed = CLOSED_FORM[op_type]("__in", const_val, symbolic.symstr(trip_count))

    _replace_loop_with_closed_form(parent, loop, accum, accum_subset, closed)
    return True


def _is_loop_invariant_symbol(name: str, loop: LoopRegion, sdfg: SDFG, sdfg_free_symbols: Container[str]) -> bool:
    """Whether a name is an SDFG symbol the loop never redefines."""
    if name == loop.loop_variable:
        return False
    if name not in sdfg.symbols and name not in sdfg.constants and name not in sdfg_free_symbols:
        return False
    # An assignment anywhere under the loop, a nested branch included, makes it vary.
    return not any(name in e.data.assignments for e in loop.all_interstate_edges())


def step_is_loop_invariant(
    step_names: Iterable[object], loop: LoopRegion, sdfg: SDFG, sdfg_free_symbols: Container[str]
) -> bool:
    """Whether a candidate step is loop-invariant."""
    return all(_is_loop_invariant_symbol(str(s), loop, sdfg, sdfg_free_symbols) for s in step_names)


class TaskletIV(NamedTuple):
    """One tasklet's ``__out = __in OP const`` induction-variable shape."""

    accum: str  #: container the update eventually writes (after any staging transients)
    subset: str  #: the single-element, loop-invariant accumulator slot
    op_type: type[ast.operator]  #: ``ast.Add`` / ``ast.Mult``
    const_val: Any  #: numeric literal, or a source string over loop-invariant symbols
    in_edge: MultiConnectorEdge[
        mm.Memlet
    ]  #: the carried read edge into the tasklet (``in_edge.dst`` is the tasklet itself)
    write_edge: MultiConnectorEdge[mm.Memlet]  #: the tasklet's update write edge
    reads_accum: bool  #: the carried read traces back to ``accum[subset]`` (a true recurrence)


def integer_bounds(loop: LoopRegion, sdfg: SDFG) -> tuple | None:
    """``(start, end, stride)`` when they are integers, which a trip count needs: ``i < n / 2`` has no last value."""
    resolver = SymbolResolver()
    return loop_analysis.iterator_range(loop, resolver.symbols_at_block(loop), resolver.facts_at(loop.parent_graph))


def symbol_bounds(loop: LoopRegion, sdfg: SDFG) -> tuple | None:
    """:func:`integer_bounds` that a tasklet can spell: symbols only, as code there names no container."""
    bounds = integer_bounds(loop, sdfg)
    if bounds is None or any(name in sdfg.arrays for name in loop_analysis.read_names(bounds)):
        return None
    return bounds


def has_bounded_trip_count(loop: LoopRegion, sdfg: SDFG) -> bool:
    """Whether trip count is a provable nonnegative integer."""
    bounds = integer_bounds(loop, sdfg)
    if bounds is None or bounds[2] == 0:
        return False
    start, end, stride = bounds
    try:
        trips = symbolic.evaluate(trip_count(loop, start, end, stride, sdfg), sdfg.constants)
    except (TypeError, ValueError, sympy.SympifyError):
        return False
    if isinstance(trips, (int, np.integer)):
        return trips >= 0
    # ``is_nonnegative`` is a three-valued sympy fact: ``None`` when unknown, which refuses.
    return isinstance(trips, sympy.Integer) and bool(trips.is_nonnegative)


def geometric_form_is_safe(loop: LoopRegion, sdfg: SDFG, factor: Any) -> bool:
    """Numeric factor in [-1, 1] cannot overflow; symbolic factors or trip counts refuse."""
    return (
        has_bounded_trip_count(loop, sdfg)
        and isinstance(factor, (int, float))
        and not isinstance(factor, bool)
        and (isinstance(factor, int) or np.isfinite(factor))
        and abs(factor) <= 1
    )


def carried_closed_form(loop: LoopRegion, iv: TaskletIV, sdfg: SDFG) -> type[ast.operator] | None:
    """Classify an IV from the carried-value record; geometric needs safety proof."""
    # Lazy: carried -> contraction -> loop_distribution imports this module's rewrite helpers.
    from dace.transformation.passes.canonicalize.idiom_recognition.carried import ACC_PREV, carried_values

    for carried in carried_values(loop):
        if carried.container != iv.accum or str(carried.subset) != iv.subset or carried.guard is not None:
            continue
        split = split_linear_in_carry(carried.update, ACC_PREV)
        if split is None:
            return None
        coefficient, offset = split
        if symbolic.simplify(offset) == 0 and iv.op_type is ast.Mult:
            return ast.Mult if geometric_form_is_safe(loop, sdfg, iv.const_val) else None
        if symbolic.simplify(coefficient - 1) == 0:
            return ast.Add if iv.op_type is ast.Add else None
        return None
    return None


def _extract_iv(
    loop: LoopRegion, sdfg: SDFG, sdfg_free_symbols: Container[str]
) -> tuple[str, str, type, object, object] | None:
    """Pattern-match a SINGLE-tasklet loop body."""
    if not loop.loop_variable:
        return None

    blocks = loop.nodes()
    if len(blocks) != 1 or not isinstance(blocks[0], SDFGState):
        return None
    state = blocks[0]

    tasklet = None
    for n in state.nodes():
        if isinstance(n, nodes.Tasklet):
            if tasklet is not None:
                return None
            tasklet = n
        elif not isinstance(n, nodes.AccessNode):
            return None
    if tasklet is None:
        return None

    bounds = symbol_bounds(loop, sdfg)
    if bounds is None:
        return None
    start, end, stride = bounds
    iv = extract_tasklet_iv(tasklet, state, loop, sdfg, sdfg_free_symbols)
    if iv is None or not iv.reads_accum or carried_closed_form(loop, iv, sdfg) != iv.op_type:
        return None
    # The whole loop goes: a sink other than the accumulator is a copy of its running value that would go with it
    if any(n.data != iv.accum for n in state.sink_nodes()):
        return None

    return iv.accum, iv.subset, iv.op_type, iv.const_val, trip_count(loop, start, end, stride, sdfg)


def trip_count(
    loop: LoopRegion,
    start: symbolic.SymbolicType,
    end: symbolic.SymbolicType,
    stride: symbolic.SymbolicType,
    sdfg: SDFG,
) -> symbolic.SymbolicType:
    """Trip count over inclusive [start, end]; zero when provably empty."""
    trip = symbolic.simplify(symbolic.py_floor(end - start, stride) + 1)
    return trip if loop_analysis.provably_runs(loop, 0, sdfg.facts()) else sympy.Max(0, trip)


def tasklet_increment(
    tasklet: nodes.Tasklet, loop: LoopRegion, sdfg: SDFG, sdfg_free_symbols: Container[str]
) -> tuple[type, str, Any] | None:
    """Operator, carrier and loop-invariant step of a Python tasklet."""
    if tasklet.code.language != dtypes.Language.Python:
        return None

    try:
        tree = ast.parse((tasklet.code.as_string or "").strip())
    except SyntaxError:
        return None
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assign):
        return None
    # Strip frontend ``dace.<type>`` casts before matching.
    rhs = _UnwrapTypecasts().visit(tree.body[0].value)
    if not isinstance(rhs, ast.BinOp) or type(rhs.op) not in CLOSED_FORM:
        return None

    # The carrier is a bare input connector, the increment anything loop-invariant (``2.5``, a symbol ``step``).
    in_connector_names = OrderedSet(tasklet.in_connectors)

    def _is_carrier(node: ast.AST) -> bool:
        return isinstance(node, ast.Name) and node.id in in_connector_names

    # EXACTLY one side may be a connector.
    if _is_carrier(rhs.left) and not _is_carrier(rhs.right):
        var_conn, other = rhs.left.id, rhs.right
    elif _is_carrier(rhs.right) and not _is_carrier(rhs.left):
        var_conn, other = rhs.right.id, rhs.left
    else:
        return None

    if isinstance(other, ast.Constant):
        if not isinstance(other.value, (int, float)):
            return None
        const_val = other.value
    else:
        for sub in ast.walk(other):
            if not isinstance(sub, ast.Name) or sub.id == "dace" or sub.id in SPLICEABLE_BUILTINS:
                continue  # a dtype-cast root, not an operand
            # Every remaining name must be a loop-invariant symbol.
            if not step_is_loop_invariant([sub.id], loop, sdfg, sdfg_free_symbols):
                return None
        const_val = ast.unparse(other)
    return type(rhs.op), var_conn, const_val


def extract_tasklet_iv(
    tasklet: nodes.Tasklet, state: SDFGState, loop: LoopRegion, sdfg: SDFG, sdfg_free_symbols: Container[str]
) -> TaskletIV | None:
    """Match one tasklet against the __out = __in OP const shape."""
    increment = tasklet_increment(tasklet, loop, sdfg, sdfg_free_symbols)
    if increment is None:
        return None
    op_type, var_conn, const_val = increment

    in_edges = value_edges(state.in_edges(tasklet))
    out_edges = value_edges(state.out_edges(tasklet))
    if len(in_edges) != 1 or len(out_edges) != 1:
        return None
    (in_edge,) = in_edges
    (write_edge,) = out_edges
    # A WCR store is ``acc = wcr(acc, rhs)``, not this recurrence.
    if in_edge.data.wcr is not None or write_edge.data.wcr is not None:
        return None
    if in_edge.dst_conn != var_conn:
        return None
    if not isinstance(write_edge.dst, nodes.AccessNode):
        return None

    write_subset = write_edge.data.subset
    loop_var_sym = symbolic.pystr_to_symbolic(loop.loop_variable)
    if subset_uses_symbol(write_subset, loop_var_sym):
        return None
    if constant_element_count(write_subset, sdfg.facts()) != 1:
        return None

    final_accum, final_subset, walked = chase_forward_to_accum(state, sdfg, write_edge.dst, write_subset, sdfg.facts())
    if final_accum not in sdfg.arrays:
        return None
    # An integer accumulator truncates every iteration, which no closed form of a fractional step reproduces
    if isinstance(const_val, float) and np.issubdtype(sdfg.arrays[final_accum].dtype.type, np.integer):
        return None
    # The eventual write subset must also be loop-invariant.
    if subset_uses_symbol(final_subset, loop_var_sym):
        return None

    # Trace the input back to the same accumulator slot to prove a recurrence.
    src = in_edge.src
    if not isinstance(src, nodes.AccessNode):
        return None
    desc = sdfg.arrays.get(src.data)
    if desc is None:
        return None
    src_name, src_subset = src.data, in_edge.data.subset
    # ``is_empty()`` first: ordering edges are never the staging copy.
    staged = value_edges(state.in_edges(src))
    if desc.transient and len(staged) == 1:
        pred = staged[0]
        if not isinstance(pred.src, nodes.AccessNode) or pred.data.get_src_subset(pred, state) is None:
            return None
        src_name, src_subset = pred.src.data, pred.data.get_src_subset(pred, state)
    reads_accum = src_name == final_accum and str(src_subset) == str(final_subset)

    return TaskletIV(final_accum, str(final_subset), op_type, const_val, in_edge, write_edge, reads_accum)


def closed_form_state(
    parent: ControlFlowRegion,
    label: str,
    accum_name: str,
    accum_subset: str,
    closed_form: str,
    is_start_block: bool = False,
) -> SDFGState:
    """Fresh state writing a closed form back to the accumulator."""

    new_state = parent.add_state(label, is_start_block=is_start_block)
    accum_r = new_state.add_read(accum_name)
    accum_w = new_state.add_write(accum_name)
    tasklet = new_state.add_tasklet(
        label + "_tlt", dict.fromkeys(["__in"]), dict.fromkeys(["__out"]), f"__out = {closed_form}"
    )
    new_state.add_edge(accum_r, None, tasklet, "__in", mm.Memlet(data=accum_name, subset=accum_subset))
    new_state.add_edge(tasklet, "__out", accum_w, None, mm.Memlet(data=accum_name, subset=accum_subset))
    return new_state


def _replace_loop_with_closed_form(
    parent: ControlFlowRegion, loop: LoopRegion, accum_name: str, accum_subset: str, closed_form: str
) -> None:
    """Swap ``loop`` for a state whose tasklet writes the closed form back to ``accum_name[accum_subset]``."""
    was_start = parent.start_block is loop
    in_edges = list(parent.in_edges(loop))
    out_edges = list(parent.out_edges(loop))

    new_state = closed_form_state(parent, loop.label + "_iv_closed", accum_name, accum_subset, closed_form, was_start)

    for e in in_edges:
        parent.add_edge(e.src, new_state, e.data)
    for e in out_edges:
        parent.add_edge(new_state, e.dst, e.data)
    parent.remove_node(loop)


# Use-site closed-form substitution (SCEV expansion) for a DATA accumulator


def trip_index(loop: LoopRegion, start: symbolic.SymbolicType, stride: symbolic.SymbolicType) -> symbolic.SymbolicType:
    """Trip index of the iteration running with the loop variable."""
    return symbolic.simplify(symbolic.py_floor(symbolic.pystr_to_symbolic(loop.loop_variable) - start, stride))


class ReplaceConnectorWithClosedForm(ast.NodeTransformer):
    """Splice ``closed_form`` in for every READ of input connector ``conn`` in a tasklet body."""

    def __init__(self, conn: str, closed_form: str) -> None:
        self.conn = conn
        self.closed_form = closed_form

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id != self.conn or not isinstance(node.ctx, ast.Load):
            return node
        return ast.parse(self.closed_form, mode="eval").body


def splice_closed_form(tasklet: nodes.Tasklet, conn: str, closed_form: str) -> None:
    """Rewrite a tasklet so connector reads evaluate the closed form."""
    tree = ReplaceConnectorWithClosedForm(conn, closed_form).visit(ast.parse((tasklet.code.as_string or "").strip()))
    ast.fix_missing_locations(tree)
    tasklet.code = properties.CodeBlock(astutils.unparse(tree), dtypes.Language.Python)


class UseSitePlan(NamedTuple):
    """The validated rewrite for one data-accumulator IV inside a multi-statement body."""

    pre_node: nodes.AccessNode  #: accumulator version holding the value on entry to the iteration
    post_node: nodes.AccessNode  #: accumulator version the IV update writes
    chain: list[nodes.AccessNode]  #: staging transients between the IV tasklet and ``post_node``
    pre_reads: list[
        MultiConnectorEdge[mm.Memlet]
    ]  #: edges whose consumer reads the PRE-update value (``t`` updates applied)
    post_reads: list[
        MultiConnectorEdge[mm.Memlet]
    ]  #: edges whose consumer reads the POST-update value (``t + 1`` applied)


def landing_version(
    state: SDFGState, sdfg: SDFG, iv: TaskletIV, pre_node: nodes.AccessNode
) -> tuple[list[nodes.AccessNode], nodes.AccessNode] | None:
    """Staging transients into the accumulator version an update lands on."""
    chain: list[nodes.AccessNode] = []
    cur = iv.write_edge.dst
    while isinstance(cur, nodes.AccessNode) and cur.data != iv.accum:
        desc = sdfg.arrays.get(cur.data)
        if desc is None or not desc.transient or state.in_degree(cur) != 1 or state.out_degree(cur) != 1:
            return None
        chain.append(cur)
        cur = state.out_edges(cur)[0].dst
    if not isinstance(cur, nodes.AccessNode) or cur.data != iv.accum or cur is pre_node:
        return None
    return chain, cur


def slot_reads(
    state: SDFGState, iv: TaskletIV, entry_versions: list[nodes.AccessNode], post_node: nodes.AccessNode
) -> tuple[list[MultiConnectorEdge[mm.Memlet]], list[MultiConnectorEdge[mm.Memlet]]] | None:
    """Entry-version and updated-version reads splicible with the closed form."""
    pre_reads: list[MultiConnectorEdge[mm.Memlet]] = []
    post_reads: list[MultiConnectorEdge[mm.Memlet]] = []
    for node in entry_versions + [post_node]:
        bucket = post_reads if node is post_node else pre_reads
        for e in state.out_edges(node):
            if e is iv.in_edge:
                continue  # the IV update's own carried read, which the rewrite deletes
            # An ordering edge out of a version we are about to delete would lose the order it enforces.
            if e.data is None or e.data.is_empty():
                return None
            if not isinstance(e.dst, nodes.Tasklet) or e.dst.code.language != dtypes.Language.Python:
                return None
            if e.dst_conn is None or e.data.data != iv.accum or str(e.data.subset) != iv.subset:
                return None
            try:
                ast.parse((e.dst.code.as_string or "").strip())
            except SyntaxError:
                return None  # unparseable consumer -> cannot splice the closed form into it
            bucket.append(e)
    return pre_reads, post_reads


def plan_use_site_substitution(state: SDFGState, sdfg: SDFG, iv: TaskletIV) -> UseSitePlan | None:
    """Validate a use-site expansion and enumerate its reads."""
    pre_node = iv.in_edge.src
    if not isinstance(pre_node, nodes.AccessNode) or pre_node.data != iv.accum:
        return None  # the carried read is staged through a transient -> entry value not directly readable
    if iv.in_edge.data.data != iv.accum or str(iv.in_edge.data.subset) != iv.subset:
        return None

    landed = landing_version(state, sdfg, iv, pre_node)
    if landed is None:
        return None
    chain, post_node = landed

    # Ordering (empty) edges are not writes; the frontend hangs them around the update to sequence the WAR.
    versions = [n for n in state.nodes() if isinstance(n, nodes.AccessNode) and n.data == iv.accum]
    if [n for n in versions if data_in_edges(state, n)] != [post_node]:
        return None  # a second write to the slot -> the value a read sees is no longer this recurrence
    (write_in,) = data_in_edges(state, post_node)
    if write_in.data.wcr is not None:  # an accumulation into the slot, not this recurrence's store
        return None
    written = write_in.data.subset if write_in.data.data == iv.accum else write_in.data.dst_subset
    if written is None or str(written) != iv.subset:
        return None
    # Every unwritten version holds the ENTRY value
    entry_versions = [n for n in versions if n is not post_node]
    reachable_from_update = OrderedSet(sdutil.dfs_conditional(state, sources=[post_node]))
    if any(n in reachable_from_update for n in entry_versions):
        return None

    reads = slot_reads(state, iv, entry_versions, post_node)
    if reads is None:
        return None
    pre_reads, post_reads = reads
    # Ordering edges INTO the update are vacuous once the write is gone
    if post_reads and len(state.in_edges(post_node)) != 1:
        return None
    return UseSitePlan(pre_node, post_node, chain, pre_reads, post_reads)


def try_substitute_use_site_iv(
    parent: ControlFlowRegion, loop: LoopRegion, sdfg: SDFG, sdfg_free_symbols: Container[str]
) -> bool:
    """Expand a data accumulator closed form at use sites."""
    if not loop.loop_variable:
        return False
    blocks = loop.nodes()
    if len(blocks) != 1 or not isinstance(blocks[0], SDFGState):
        return False
    state = blocks[0]
    tasklets = []
    for n in state.nodes():
        if isinstance(n, nodes.Tasklet):
            tasklets.append(n)
        elif not isinstance(n, nodes.AccessNode):
            return False  # a Map / NestedSDFG scope hides the per-iteration execution order
    if len(tasklets) < 2:
        return False  # a single-statement body is _try_substitute's whole-loop collapse instead

    bounds = symbol_bounds(loop, sdfg)
    if bounds is None or bounds[2] == 0:
        return False
    start, end, stride = bounds

    for tasklet in tasklets:
        iv = extract_tasklet_iv(tasklet, state, loop, sdfg, sdfg_free_symbols)
        if iv is None or not iv.reads_accum or carried_closed_form(loop, iv, sdfg) != iv.op_type:
            continue
        plan = plan_use_site_substitution(state, sdfg, iv)
        if plan is None:
            continue
        apply_use_site_substitution(parent, loop, state, iv, plan, start, end, stride)
        return True
    return False


def apply_use_site_substitution(
    parent: ControlFlowRegion,
    loop: LoopRegion,
    state: SDFGState,
    iv: TaskletIV,
    plan: UseSitePlan,
    start: symbolic.SymbolicType,
    end: symbolic.SymbolicType,
    stride: symbolic.SymbolicType,
) -> None:
    """Commit a validated use-site rewrite."""

    t = trip_index(loop, start, stride)
    # Splice first (the edges still name their consumer + connector), then re-point.
    for reads, applied in ((plan.pre_reads, t), (plan.post_reads, symbolic.simplify(t + 1))):
        count = symbolic.symstr(applied)
        for e in reads:
            splice_closed_form(e.dst, e.dst_conn, CLOSED_FORM[iv.op_type](e.dst_conn, iv.const_val, count))
    # Post-update readers now compute from the entry value, so they read the entry version.
    for e in plan.post_reads:
        state.remove_edge(e)
        state.add_edge(plan.pre_node, e.src_conn, e.dst, e.dst_conn, mm.Memlet(data=iv.accum, subset=iv.subset))

    state.remove_node(iv.in_edge.dst)  # the IV tasklet
    for n in plan.chain:
        state.remove_node(n)
    state.remove_node(plan.post_node)
    # Drop unread versions of the slot and their ordering edges.
    for n in [v for v in state.nodes() if isinstance(v, nodes.AccessNode) and v.data == iv.accum]:
        if not value_edges(state.out_edges(n)):
            state.remove_node(n)

    # The loop no longer updates the accumulator; materialise the value it used to leave behind.
    trips = trip_count(loop, start, end, stride, parent.sdfg)
    closed = CLOSED_FORM[iv.op_type]("__in", iv.const_val, symbolic.symstr(trips))
    iv_post = closed_form_state(parent, loop.label + "_iv_use_post", iv.accum, iv.subset, closed)
    for oe in list(parent.out_edges(loop)):
        parent.add_edge(iv_post, oe.dst, oe.data)
        parent.remove_edge(oe)
    parent.add_edge(loop, iv_post, InterstateEdge())


# Iedge-based IV substitution (multi-statement bodies)


def _symbol_updated_in_other_loop(loop: LoopRegion, sym_name: str) -> bool:
    """Whether ``sym_name`` is also stepped by a loop nested inside ``loop``."""
    inner = [r for r in loop.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion) and r is not loop]
    return any(sym_name in (e.data.assignments or {}) for region in inner for e in region.edges())


def branch_increments(br: ControlFlowRegion) -> dict[str, list[tuple[Edge[InterstateEdge], symbolic.SymbolicType]]]:
    """Per-symbol interstate increments adding a number, with deltas."""
    incs: dict[str, list[tuple[Edge[InterstateEdge], symbolic.SymbolicType]]] = {}
    for e in br.edges():
        for lhs, rhs in (e.data.assignments or {}).items():
            try:
                delta = symbolic.simplify(
                    as_expr(symbolic.pystr_to_symbolic(rhs)) - as_expr(symbolic.pystr_to_symbolic(lhs))
                )
            except Exception:
                continue
            if as_basic(delta).is_number:
                incs.setdefault(lhs, []).append((e, delta))
    return incs


def uniform_increment(
    loop: LoopRegion,
    cb: ConditionalBlock,
    branches: list[ControlFlowRegion],
    per: list[dict],
    sym: str,
    sdfg: SDFG,
    sdfg_free_symbols: Container[str],
) -> tuple[Any, str] | None:
    """Common step every branch adds and which side the hoist goes on."""
    if sym == loop.loop_variable or (sym not in sdfg.symbols and sym not in sdfg_free_symbols):
        return None
    if any(len(p[sym]) != 1 for p in per):
        return None  # a branch increments sym more than once
    steps = OrderedSet(p[sym][0][1] for p in per)
    if len(steps) != 1:
        return None  # branches disagree on the step
    branch_edges = OrderedSet(id(p[sym][0][0]) for p in per)
    if any(sym in (e2.data.assignments or {}) and id(e2) not in branch_edges for e2 in loop.all_interstate_edges()):
        return None  # sym also written outside the per-branch increments (incl. nested) -> not clean
    if sym in {str(s) for code in cb.get_meta_codeblocks() for s in code.get_free_symbols()}:
        return None  # a guard reading the counter: hoisted before it, the increment would change the branch taken
    # Branches not reading ``sym`` do not vote (none reading -> 'after')
    sides = OrderedSet(_consistent_use_side(br, p[sym][0][0], sym) for br, p in zip(branches, per))
    sides.discard("unused")
    if not sides:
        return next(iter(steps)), "after"
    if len(sides) == 1 and next(iter(sides)) in ("after", "before"):
        return next(iter(steps)), next(iter(sides))
    return None


def hoist_increment(loop: LoopRegion, cb: ConditionalBlock, per: list[dict], sym: str, step: Any, side: str) -> None:
    """Strip a symbol increment from branches onto one side edge."""
    for p in per:
        e, _ = p[sym][0]
        assigns = dict(e.data.assignments)
        assigns.pop(sym, None)
        e.data.assignments = assigns
    was_start = loop.start_block is cb
    hoist = loop.add_state(cb.label + "_iv_hoist")
    new_rhs = symbolic.symstr(symbolic.pystr_to_symbolic(sym) + step)
    if side == "after":
        for ie in list(loop.in_edges(cb)):
            loop.add_edge(ie.src, hoist, ie.data)
            loop.remove_edge(ie)
        loop.add_edge(hoist, cb, InterstateEdge(assignments={sym: new_rhs}))
        if was_start:
            loop.start_block = loop.node_id(hoist)
    else:
        for oe in list(loop.out_edges(cb)):
            loop.add_edge(hoist, oe.dst, oe.data)
            loop.remove_edge(oe)
        loop.add_edge(cb, hoist, InterstateEdge(assignments={sym: new_rhs}))


def _hoist_branch_uniform_iv(loop: LoopRegion, sdfg: SDFG, sdfg_free_symbols: Container[str]) -> bool:
    """Hoist a branch-uniform increment onto one interstate edge."""
    for cb in [b for b in loop.nodes() if isinstance(b, ConditionalBlock)]:
        conds = [c for c, _ in cb.branches]
        branches = [br for _, br in cb.branches]
        if len(branches) < 2 or all(c is not None for c in conds):
            continue  # no else branch -> a path skips the increment -> unsound to hoist
        per = [branch_increments(br) for br in branches]
        common = set.intersection(*[set(p) for p in per]) if per else set()
        # Sorted so hoisting order does not depend on string hashing.
        for sym in sorted(common):
            found = uniform_increment(loop, cb, branches, per, sym, sdfg, sdfg_free_symbols)
            if found is None:
                continue
            hoist_increment(loop, cb, per, sym, *found)
            return True
    return False


def partition_uses(
    loop: LoopRegion, iv_edge: Edge[InterstateEdge], sym_name: str, reject_cycle: bool = False
) -> tuple[list[ControlFlowBlock | Edge[InterstateEdge]], list[ControlFlowBlock | Edge[InterstateEdge]]] | None:
    """Split body uses strictly before and after an increment edge."""
    before = OrderedSet(sdutil.dfs_conditional(loop, sources=[iv_edge.src], reverse=True))
    before.add(iv_edge.src)
    after = OrderedSet(sdutil.dfs_conditional(loop, sources=[iv_edge.dst]))
    after.add(iv_edge.dst)
    early: list[ControlFlowBlock | Edge[InterstateEdge]] = []
    late: list[ControlFlowBlock | Edge[InterstateEdge]] = []
    for b in loop.nodes():
        if reject_cycle and b in before and b in after:
            return None  # the increment sits on a cycle
        if sym_name in (str(s) for s in b.free_symbols):
            if b in before:
                early.append(b)
            elif b in after:
                late.append(b)
            else:
                return None  # neither strictly before nor after the increment
    for e in loop.edges():
        if e is iv_edge or sym_name not in (str(s) for s in e.data.free_symbols):
            continue
        if e.dst in before:  # the edge completes at-or-before the increment's source
            early.append(e)
        elif e.src in after:  # the edge starts at-or-after the increment's destination
            late.append(e)
        else:
            return None
    return early, late


def _consistent_use_side(loop: LoopRegion, iv_edge: Edge[InterstateEdge], sym_name: str) -> str | None:
    """Which side of an increment every use runs on."""
    sides = partition_uses(loop, iv_edge, sym_name)
    if sides is None:
        return None
    early, late = sides
    if early and late:
        return None  # straddles the increment -> per-block offsets needed (unsupported)
    if early:
        return "before"
    if late:
        return "after"
    return "unused"  # no body use -> either offset reproduces the (absent) reads


def straddling_uses(loop: LoopRegion, iv_edge: Edge[InterstateEdge], sym_name: str) -> tuple[list, list] | None:
    """Reads before and after the increment when every use lies strictly on one side."""
    sides = partition_uses(loop, iv_edge, sym_name, reject_cycle=True)
    if sides is None:
        return None
    early, late = sides
    return [iv_edge, *early], late


def _preloop_symbol_value(parent: ControlFlowRegion, loop: LoopRegion, sym_name: str) -> symbolic.SymbolicType | None:
    """Value a symbol holds on loop entry, if locally provable."""
    in_edges = list(parent.in_edges(loop))
    if not in_edges:
        return None
    vals: OrderedSet[symbolic.SymbolicType] = OrderedSet()
    for e in in_edges:
        rhs = (e.data.assignments or {}).get(sym_name)
        if rhs is None:
            return None
        value = parse_or_none.parse_or_none(rhs)
        if value is None:
            return None
        vals.add(value)
    if len(vals) != 1:
        return None
    (val,) = vals
    if loop.loop_variable in (str(s) for s in as_basic(val).free_symbols):
        return None  # references the loop variable, which is undefined before the loop
    return val


def derived_definition(
    loop: LoopRegion, e: Any, sdfg: SDFG, sdfg_free_symbols: Container[str]
) -> tuple[str, symbolic.SymbolicType] | None:
    """Single unconditional sym := f(i) definition from loop invariants."""
    loop_var = loop.loop_variable
    if e.data.condition.as_string not in ("1", "True", "(1)") or len(e.data.assignments) != 1:
        return None
    ((sym, rhs),) = e.data.assignments.items()
    if sym == loop_var or (sym not in sdfg.symbols and sym not in sdfg_free_symbols):
        return None
    rhs_expr = parse_or_none.parse_or_none(rhs)
    if rhs_expr is None:
        return None
    # Array-dependent values are data gathers and would put array reads in subsets.
    if symbolic.arrays(rhs):
        return None
    free = OrderedSet(str(s) for s in rhs_expr.free_symbols)
    if sym in free:
        return None  # self-reference -> a recurrence, not a derived symbol
    if not all(s == loop_var or _is_loop_invariant_symbol(s, loop, sdfg, sdfg_free_symbols) for s in free):
        return None  # depends on another loop-carried symbol -> substitute that first (fixed point)
    if any(oe is not e and sym in (oe.data.assignments or {}) for oe in loop.all_interstate_edges()):
        return None  # sym written elsewhere (incl. a NESTED loop, s141) -> not a clean single definition
    # Container shapes live outside the loop; inlining would strand the descriptor on an unassigned symbol.
    if any(sym in {str(s) for s in desc.free_symbols} for desc in sdfg.arrays.values()):
        return None
    return sym, rhs_expr


def derived_body_value(
    parent: ControlFlowRegion, loop: LoopRegion, e: Any, sym: str, rhs_expr: symbolic.SymbolicType
) -> symbolic.SymbolicType | None:
    """Body value of a derived symbol: f(i) after, f(i-stride) before when entry matches."""
    side = _consistent_use_side(loop, e, sym)
    if side in ("after", "unused"):
        return rhs_expr
    if side != "before":
        return None  # uses straddle the definition -> per-block offsets needed (unsupported)
    start = loop_analysis.get_init_assignment(loop)
    stride = loop_analysis.get_loop_stride(loop)
    if start is None or stride is None:
        return None
    if any(oe.data.condition.as_string not in ("1", "True", "(1)") for oe in loop.edges()):
        return None
    entry = _preloop_symbol_value(parent, loop, sym)
    if entry is None:
        return None
    loop_var_sym = symbolic.pystr_to_symbolic(loop.loop_variable)
    if symbolic.simplify(entry - rhs_expr.subs(loop_var_sym, start - stride)) != 0:
        return None
    return symbolic.simplify(rhs_expr.subs(loop_var_sym, loop_var_sym - stride))


def materialize_derived_value(
    parent: ControlFlowRegion, loop: LoopRegion, sym: str, rhs_expr: symbolic.SymbolicType
) -> None:
    """Assign the last-iteration value after the loop, guarding empty trips."""
    bounds = integer_bounds(loop, loop.sdfg)
    if bounds is None:
        return
    start, end, stride = bounds
    last = start + symbolic.py_floor(end - start, stride) * stride
    post_val = symbolic.symstr(rhs_expr.subs(symbolic.pystr_to_symbolic(loop.loop_variable), last))
    dsym_post = parent.add_state(loop.label + "_dsym_post")
    for oe in list(parent.out_edges(loop)):
        parent.add_edge(dsym_post, oe.dst, oe.data)
        parent.remove_edge(oe)
    spare = trip_count(loop, start, end, stride, loop.sdfg) - 1
    if symbolic.provably_nonnegative(symbolic.simplify(spare), loop.sdfg.facts()) or not loop_analysis.read_outside(
        loop.sdfg, loop, {sym}, set()
    ):
        parent.add_edge(loop, dsym_post, InterstateEdge(assignments={sym: post_val}))
        return
    ran = ConditionalBlock(loop.label + "_dsym_ran")
    branch = ControlFlowRegion(loop.label + "_dsym_set")
    first = branch.add_state(is_start_block=True)
    branch.add_edge(first, branch.add_state(), InterstateEdge(assignments={sym: post_val}))
    ran.add_branch(properties.CodeBlock(f"({symbolic.symstr(spare)}) >= 0"), branch)
    parent.add_node(ran)
    parent.add_edge(loop, ran, InterstateEdge())
    parent.add_edge(ran, dsym_post, InterstateEdge())


def _try_substitute_derived_symbol(
    parent: ControlFlowRegion, loop: LoopRegion, sdfg: SDFG, sdfg_free_symbols: Container[str]
) -> bool:
    """Inline a loop-variable-defined symbol."""
    if not loop.loop_variable:
        return False
    for e in loop.edges():
        found = derived_definition(loop, e, sdfg, sdfg_free_symbols)
        if found is None:
            continue
        sym, rhs_expr = found
        body_expr = derived_body_value(parent, loop, e, sym, rhs_expr)
        if body_expr is None:
            continue
        # The value after the loop is that of its last iteration, so a later reader needs integer bounds
        if integer_bounds(loop, sdfg) is None and loop_analysis.read_outside(sdfg, loop, {sym}, set()):
            continue
        # The values after the loop are proven with the facts of the graph without the assignment
        with memoize_facts(sdfg, active=False):
            e.data.assignments = {}
            loop.replace_dict({sym: symbolic.symstr(body_expr)})
            materialize_derived_value(parent, loop, sym, rhs_expr)
        return True
    return False


def staged_iedge_rhs(rhs: str, src_state: SDFGState, sdfg: SDFG) -> symbolic.SymbolicType | None:
    """Arithmetic an interstate RHS stands for through a staging transient, else None."""
    desc = sdfg.arrays.get(rhs)
    if desc is None or not desc.transient or desc.total_size != 1 or not isinstance(src_state, SDFGState):
        return None
    writes = [n for n in src_state.data_nodes() if n.data == rhs and is_written(src_state, n)]
    if len(writes) != 1 or src_state.in_degree(writes[0]) != 1:
        return None
    in_edge = src_state.in_edges(writes[0])[0]
    tasklet = in_edge.src
    if (
        not isinstance(tasklet, nodes.Tasklet)
        or src_state.in_degree(tasklet) > 0
        or src_state.out_degree(tasklet) != 1
        or tasklet.has_side_effects(sdfg)
    ):
        return None
    stmt = tasklet_assignment(tasklet)
    if stmt is None:
        return None
    if astutils.rname(stmt.targets[0]) != in_edge.src_conn:
        return None
    value = _UnwrapTypecasts().visit(copy.deepcopy(stmt.value))
    return parse_or_none.parse_or_none(astutils.unparse(value))


def iedge_iv(loop: LoopRegion, sdfg: SDFG, sdfg_free_symbols: Container[str]) -> tuple[Any, str, Any] | None:
    """Single unconditional sym := sym + step edge with SDFG-symbol sym, else None."""
    iv_candidate = None
    for e in loop.edges():
        if e.data.condition.as_string not in ("1", "True", "(1)"):
            return None
        for lhs, rhs in e.data.assignments.items():
            diff = edge_step(lhs, rhs, e, loop, sdfg, sdfg_free_symbols)
            if diff is None:
                continue
            other_writers = [oe for oe in loop.all_interstate_edges() if oe is not e and lhs in oe.data.assignments]
            if other_writers:
                continue
            if iv_candidate is not None:
                return None  # >1 IV pattern; defer to a future multi-IV extension
            iv_candidate = (e, lhs, diff)
    return iv_candidate


def edge_step(
    lhs: str, rhs: str, edge: Any, loop: LoopRegion, sdfg: SDFG, sdfg_free_symbols: Container[str]
) -> Any | None:
    """Step of lhs := lhs + step with an admissible invariant step, else None."""
    staged = staged_iedge_rhs(rhs, edge.src, sdfg)
    rhs_expr = parse_or_none.parse_or_none(rhs) if staged is None else staged
    if not isinstance(rhs_expr, sympy.Expr):
        return None  # a comparison or another non-arithmetic right-hand side
    diff = symbolic.simplify(rhs_expr - as_expr(symbolic.pystr_to_symbolic(lhs)))
    names = {str(name) for name in as_basic(diff).free_symbols}
    if lhs in names:
        return None  # ``lhs := 2*lhs``: not an additive step
    # A numeric literal is always admissible; a step over the loop variable is summed (see stepped_total).
    if not as_basic(diff).is_number and not step_is_loop_invariant(
        names - {loop.loop_variable}, loop, sdfg, sdfg_free_symbols
    ):
        return None
    if lhs == loop.loop_variable:
        return None
    if lhs not in sdfg.symbols and lhs not in sdfg_free_symbols:
        return None
    return diff


def stepped_total(
    step: Any, loop: LoopRegion, start: symbolic.SymbolicType, stride: symbolic.SymbolicType, trips: Any
) -> Any | None:
    """Total of sym := sym + step over trips; closed sum for loop-variable polynomials."""
    itervar = symbolic.pystr_to_symbolic(loop.loop_variable)
    if itervar not in as_basic(step).free_symbols:
        return trips * step
    # A polynomial step sums the same from any start; ``Max(0, l)`` is none unless the range already folded it to ``l``.
    if not as_basic(stride).is_number or stride <= 0:
        return None
    trip = sympy.Dummy("trip", integer=True, nonnegative=True)
    term = sympy.simplify(as_basic(step).subs(itervar, start + trip * stride))
    if not term.is_polynomial(trip):
        return None
    total = sympy.summation(term, (trip, 0, as_basic(trips) - 1))
    if total.has(sympy.Sum) or trip in total.free_symbols:
        return None
    # Exact integer sum with rational coefficients: one division of the integer numerator, not a floor per term.
    numerator, denominator = sympy.fraction(sympy.together(sympy.expand(total)))
    if denominator == 1:
        return numerator
    if not denominator.is_Integer:
        return None
    return symbolic.py_floor(sympy.expand(numerator), denominator)


def iedge_body_offset(loop: LoopRegion, iv_edge: Any, sym_name: str, norm_iter: Any) -> Any | None:
    """Body-visible trips: +1 at top (s128) or from empty start, index at bottom/sink (s318)."""
    src_is_empty_start = (
        iv_edge.src is loop.start_block and isinstance(iv_edge.src, SDFGState) and not iv_edge.src.nodes()
    )
    sinks = [b for b in loop.nodes() if loop.out_degree(b) == 0]
    dst_is_unique_empty_sink = (
        isinstance(iv_edge.dst, SDFGState)
        and not iv_edge.dst.nodes()
        and len(sinks) == 1
        and sinks[0] is iv_edge.dst
        and loop.in_degree(iv_edge.dst) == 1
    )

    if src_is_empty_start:
        body_offset = norm_iter + 1  # update-at-top: body is post-increment
    elif dst_is_unique_empty_sink:
        body_offset = norm_iter  # update-at-bottom: body is pre-increment
    else:
        # Substitutable iff every use lies on one side of the increment.
        side = _consistent_use_side(loop, iv_edge, sym_name)
        if side == "before":
            body_offset = norm_iter
        elif side == "after":
            body_offset = norm_iter + 1
        elif side == "unused":
            body_offset = norm_iter
        else:
            return None
    return body_offset


def _try_substitute_iedge_iv(
    parent: ControlFlowRegion, loop: LoopRegion, sdfg: SDFG, sdfg_free_symbols: Container[str]
) -> bool:
    """Substitute an interstate-edge IV by its closed form."""
    if not loop.loop_variable:
        return False
    iv_candidate = iedge_iv(loop, sdfg, sdfg_free_symbols)
    if iv_candidate is None:
        return False
    iv_edge, sym_name, step = iv_candidate
    if sym_name in loop_analysis.loop_header_names(loop):
        return False  # the trip count reads the counter the body changes

    bounds = integer_bounds(loop, sdfg)
    if bounds is None or bounds[2] == 0:
        return False
    start, end, stride = bounds

    # The IV symbol must be a counter PRIVATE to this loop.
    if _symbol_updated_in_other_loop(loop, sym_name):
        return False

    # Offset in trips: update at TOP (out of empty start) is seen by body (+1);
    # update into unique empty sink (BOTTOM) is not.
    sym_sym = symbolic.pystr_to_symbolic(sym_name)
    norm_iter = trip_index(loop, start, stride)

    body_offset = iedge_body_offset(loop, iv_edge, sym_name, norm_iter)
    sides = None if body_offset is not None else straddling_uses(loop, iv_edge, sym_name)
    if body_offset is None and sides is None:
        return False

    total = stepped_total(step, loop, start, stride, trip_count(loop, start, end, stride, sdfg))
    offsets = [norm_iter, norm_iter + 1] if sides is not None else [body_offset]
    seen = [stepped_total(step, loop, start, stride, offset) for offset in offsets]
    if total is None or any(value is None for value in seen):
        return False
    values = [symbolic.symstr(symbolic.simplify(as_expr(sym_sym) + value)) for value in seen]

    del iv_edge.data.assignments[sym_name]

    if sides is None:
        loop.replace_dict({sym_name: values[0]})
    else:
        for side, value in zip(sides, values):
            for element in side:
                if isinstance(element, Edge):
                    element.data.replace_dict({sym_name: value}, replace_keys=False)
                else:
                    element.replace_dict({sym_name: value})

    # Materialize ``sym + trip_count * step`` on the edge into ``iv_post`` for later readers. Without one, the
    # assignment would only feed itself and keep the enclosing body looking like it still steps a counter.
    if not read_after_loop(loop, sym_name):
        return True
    post_loop_expr = symbolic.simplify(as_expr(sym_sym) + total)
    post_loop_value = symbolic.symstr(post_loop_expr)

    # Compose into the lone assigning exit edge instead of adding a state.
    exit_edges = list(parent.out_edges(loop))
    if (
        len(exit_edges) == 1
        and exit_edges[0].data.is_unconditional()
        and list((exit_edges[0].data.assignments or {}).keys()) == [sym_name]
    ):
        exit_data = exit_edges[0].data
        composed = symbolic.pystr_to_symbolic(exit_data.assignments[sym_name]).subs(sym_sym, post_loop_expr)
        exit_data.assignments[sym_name] = symbolic.symstr(symbolic.simplify(composed))
        return True

    iv_post = parent.add_state(loop.label + "_iv_post")
    existing_out = list(parent.out_edges(loop))
    for oe in existing_out:
        parent.add_edge(iv_post, oe.dst, oe.data)
        parent.remove_edge(oe)
    iv_edge_out = InterstateEdge(assignments={sym_name: post_loop_value})
    parent.add_edge(loop, iv_post, iv_edge_out)

    return True


# Loop-carried ROTATION: a delay line becomes a shifted array read via a peeled first iteration.

#: How far the update's stored value may be chased back through staging transients before giving up.
ROTATION_CHASE_LIMIT = 4


class RematInput(NamedTuple):
    """One input connector of a cloned producer: a shifted read, or another clone."""

    conn: str  #: connector on the producer this input feeds
    container: str | None  #: array to read, when the value comes straight from memory
    subset: subsets.Subset | None  #: the element to read, ALREADY shifted back by one stride
    source: "RematSource | None"  #: producer to clone instead, when the body writes the container
    moved: bool  #: whether the shift actually changed the subset


class RematSource(NamedTuple):
    """A pure producer tasklet to re-evaluate at ``i - stride`` in place of the carried read."""

    producer: nodes.Tasklet  #: tasklet that computed the value the update stored
    out_conn: str  #: its single output connector
    inputs: list[RematInput]  #: one entry per input connector, in producer edge order
    dtype: dtypes.typeclass  #: element type the clone's result is stored as
    stage: nodes.AccessNode | None  #: transient version the update read from, when it dies with the update


class RotationPlan(NamedTuple):
    """The validated rewrite for one loop-carried rotation (delay-line) scalar."""

    accum: str  #: the carried scalar container
    src_data: str | None  #: array the rotated value comes from (``None`` when rematerializing)
    src_subset: subsets.Subset | None  #: the element to read, ALREADY shifted back by one stride
    post_node: nodes.AccessNode  #: the accumulator version the update writes
    write_state: SDFGState  #: body state holding that write
    chase: list[tuple[SDFGState, nodes.AccessNode]]  #: nodes only the update keeps alive
    reads: list[tuple[SDFGState, nodes.AccessNode]]  #: entry versions whose reads shift back
    touched: list[str]  #: containers the rewrite may leave dangling
    remat: RematSource | None = None  #: producer to clone, when the carried value is computed


def _subset_at(edge: MultiConnectorEdge[mm.Memlet], node: nodes.AccessNode) -> subsets.Subset | None:
    """The subset ``edge``'s memlet addresses in ``node``'s container (``node`` is one endpoint)."""
    memlet = edge.data
    if memlet is None:
        return None
    if not isinstance(node, nodes.AccessNode) or memlet.other_subset is None:
        return memlet.subset
    return memlet.subset if memlet.data == node.data else memlet.other_subset


def rotation_body_chain(loop: LoopRegion) -> list[SDFGState] | None:
    """Loop body as a straight-line state list, else None."""
    blocks = loop.nodes()
    if not blocks or any(not isinstance(b, SDFGState) for b in blocks):
        return None
    if len(loop.edges()) != len(blocks) - 1:
        return None
    for e in loop.edges():
        if e.data.assignments or e.data.condition.as_string not in ("1", "True", "(1)"):
            return None
    if any(loop.in_degree(b) > 1 or loop.out_degree(b) > 1 for b in blocks):
        return None
    chain: list[SDFGState] = []
    seen: OrderedSet[ControlFlowBlock] = OrderedSet()
    cur: ControlFlowBlock | None = loop.start_block
    while cur is not None:
        if cur in seen:
            return None
        seen.add(cur)
        assert isinstance(cur, SDFGState)
        chain.append(cur)
        out = loop.out_edges(cur)
        cur = out[0].dst if out else None
    if len(chain) != len(blocks):
        return None
    for st in chain:
        if any(not isinstance(n, (nodes.Tasklet, nodes.AccessNode)) for n in st.nodes()):
            return None
    return chain


def _read_after_loop(parent: ControlFlowRegion, loop: LoopRegion, sdfg: SDFG, container: str) -> bool:
    """Whether ``container`` can be READ on any path leaving ``loop``."""
    if parent is not sdfg:
        return True
    # Interstate edges, loop headers and branch conditions, where before/after is ambiguous.
    if container in loop_analysis.control_reads(sdfg):
        return True
    for blk in sdutil.dfs_conditional(sdfg, sources=[loop]):
        if blk is loop:
            continue
        for st in [blk] if isinstance(blk, SDFGState) else list(blk.states()):
            for n in st.nodes():
                if isinstance(n, nodes.AccessNode) and n.data == container and value_edges(st.out_edges(n)):
                    return True
    return False


def _body_nodes(chain: list[SDFGState], container: str) -> list[tuple[int, SDFGState, nodes.AccessNode]]:
    """Every access node for ``container`` in the body, as ``(chain index, state, node)``."""
    return [
        (si, st, n)
        for si, st in enumerate(chain)
        for n in st.nodes()
        if isinstance(n, nodes.AccessNode) and n.data == container
    ]


def _body_writes(chain: list[SDFGState], container: str) -> list[tuple[int, SDFGState, nodes.AccessNode, Any]]:
    """Every DATA write to ``container`` in the body, as ``(chain index, state, node, edge)``."""
    return [(si, st, n, e) for si, st, n in _body_nodes(chain, container) for e in value_edges(st.in_edges(n))]


def pure_producer(sdfg: SDFG, tasklet: nodes.Tasklet, out_conn: str | None, loop_var: symbolic.SymbolicType) -> bool:
    """Whether a tasklet may be re-evaluated on other inputs."""
    if len(tasklet.out_connectors) != 1 or out_conn is None or out_conn not in tasklet.out_connectors:
        return False
    if tasklet.code.language != dtypes.Language.Python:
        return False
    if str(loop_var) in tasklet.free_symbols:
        return False  # the code itself moves with the iteration; the clone would need it rewritten
    if tasklet.has_side_effects(sdfg):
        return False
    assign = tasklet_assignment(tasklet)
    if assign is None:
        return False
    target = assign.targets[0]
    if not isinstance(target, ast.Name) or target.id != out_conn:
        return False
    for node in ast.walk(assign.value):
        if isinstance(node, ast.Call):
            return False
        if isinstance(node, ast.Name) and node.id not in tasklet.in_connectors and node.id not in sdfg.symbols:
            return False  # a free name that is neither an input nor a symbol is unmodelled state
    return True


def staged_write(
    sdfg: SDFG, chain: list[SDFGState], reader_si: int, reader_node: nodes.AccessNode, reader_sub: subsets.Subset
) -> tuple[int, SDFGState, nodes.AccessNode, MultiConnectorEdge[mm.Memlet]] | None:
    """Body write whose value a read provably sees."""
    desc = sdfg.arrays.get(reader_node.data)
    if desc is None or not desc.transient:
        return None  # a non-transient may also be written from outside the body's dataflow
    staged = _body_writes(chain, reader_node.data)
    if len(staged) != 1:
        return None
    ssi, sstate, snode, sedge = staged[0]
    if ssi > reader_si:
        return None  # produced LATER in the body -> the read took a CARRIED value, not this one
    if ssi == reader_si and snode is not reader_node and not graphlib.has_path(sstate.nx, snode, reader_node):
        return None  # two versions in one state, and no dataflow path proves the producer's write ran
    write_sub = _subset_at(sedge, snode)
    if write_sub is None or constant_element_count(write_sub, sdfg.facts()) != 1 or str(write_sub) != str(reader_sub):
        return None  # a different element -> that write says nothing about the value read here
    if not isinstance(sedge.src, nodes.Tasklet):
        return None
    return ssi, sstate, snode, sedge


def remat_source(
    sdfg: SDFG,
    chain: list[SDFGState],
    loop_var: symbolic.SymbolicType,
    stride: symbolic.SymbolicType,
    reader_si: int,
    reader_node: nodes.AccessNode,
    reader_sub: subsets.Subset,
    depth: int,
) -> RematSource | None:
    """Clone chain recomputing a read at i-stride."""
    if depth >= ROTATION_CHASE_LIMIT:
        return None
    found = staged_write(sdfg, chain, reader_si, reader_node, reader_sub)
    if found is None:
        return None
    ssi, sstate, snode, sedge = found
    producer = sedge.src
    if not pure_producer(sdfg, producer, sedge.src_conn, loop_var):
        return None

    inputs: list[RematInput] = []
    for e in sstate.in_edges(producer):
        if e.data is None or e.data.is_empty():
            return None  # an ordering edge into the producer has no home on the clone
        src = e.src
        if not isinstance(src, nodes.AccessNode) or e.dst_conn is None:
            return None
        sub = _subset_at(e, src)
        if sub is None or constant_element_count(sub, sdfg.facts()) != 1:
            return None
        if _body_writes(chain, src.data):
            # Re-reading this container late would read the overwrite, so recompute it instead.
            nested = remat_source(sdfg, chain, loop_var, stride, ssi, src, sub, depth + 1)
            if nested is None:
                return None
            inputs.append(RematInput(e.dst_conn, None, None, nested, False))
            continue
        shifted: subsets.Subset = copy.deepcopy(sub)
        shifted.replace({loop_var: loop_var - stride})
        inputs.append(RematInput(e.dst_conn, src.data, shifted, None, str(shifted) != str(sub)))
    if sorted(inp.conn for inp in inputs) != sorted(producer.in_connectors):
        return None  # a connector reads nothing, so the clone would evaluate an undefined name
    return RematSource(producer, sedge.src_conn, inputs, sdfg.arrays[reader_node.data].dtype, None)


def remat_shifts(source: RematSource) -> int:
    """Leaf reads moving with the iteration variable."""
    return sum(int(inp.moved) + (remat_shifts(inp.source) if inp.source is not None else 0) for inp in source.inputs)


def rematerializable_producer(
    sdfg: SDFG,
    chain: list[SDFGState],
    accum: str,
    loop_var: symbolic.SymbolicType,
    stride: symbolic.SymbolicType,
    wsi: int,
    write_edge: MultiConnectorEdge[mm.Memlet],
) -> RematSource | None:
    """Producer whose re-evaluation at i-stride equals a stored value."""
    stage = write_edge.src
    if not isinstance(stage, nodes.AccessNode):
        return None
    sdesc = sdfg.arrays.get(stage.data)
    stage_sub = _subset_at(write_edge, stage)
    if sdesc is None or stage_sub is None or constant_element_count(stage_sub, sdfg.facts()) != 1:
        return None
    if not sdesc.transient or subset_uses_symbol(stage_sub, loop_var):
        return None  # a subset moving with i is the DIRECT shifted read, which the chase handles
    if sdesc.dtype != sdfg.arrays[accum].dtype:
        return None  # the copy into the carry CONVERTS; a clone feeding the reads would skip that
    source = remat_source(sdfg, chain, loop_var, stride, wsi, stage, stage_sub, 0)
    if source is None or not remat_shifts(source):
        return None  # nothing in the chain moves with i, so there is no delay to remove

    # Keep a staging version with its own value or another consumer; otherwise it dies with the update.
    write_state = chain[wsi]
    dies = write_state.out_degree(stage) == 1 and not value_edges(write_state.in_edges(stage))
    return source._replace(stage=stage if dies else None)


def shifted_source(
    sdfg: SDFG,
    chain: list[SDFGState],
    desc: data.Data,
    loop_var: Any,
    stride: symbolic.SymbolicType,
    wsi: int,
    write_edge: Any,
    chase: list[tuple[SDFGState, nodes.AccessNode]],
    touched: OrderedSet[str],
) -> tuple[str, Any] | None:
    """Chase a stored value to an iteration-indexed array element through staging transients."""
    cur_si, cur_node, cur_sub = wsi, write_edge.src, _subset_at(write_edge, write_edge.src)
    src_data = src_subset = None
    for _ in range(ROTATION_CHASE_LIMIT):
        if not isinstance(cur_node, nodes.AccessNode) or cur_sub is None:
            return None
        cdesc = sdfg.arrays.get(cur_node.data)
        if cdesc is None:
            return None
        if subset_uses_symbol(cur_sub, loop_var):
            src_data, src_subset = cur_node.data, cur_sub
            break
        if not cdesc.transient or constant_element_count(cur_sub, sdfg.facts()) != 1:
            return None
        staged = _body_writes(chain, cur_node.data)
        if len(staged) != 1:
            return None
        ssi, _, snode, sedge = staged[0]
        if ssi > cur_si or (ssi == cur_si and snode is not cur_node):
            return None  # written LATER in the body -> a carried value, not this iteration's
        if constant_element_count(_subset_at(sedge, snode), sdfg.facts()) != 1:
            return None
        chase.extend((st, n) for _, st, n in _body_nodes(chain, cur_node.data))
        touched.add(cur_node.data)
        cur_si, cur_node, cur_sub = ssi, sedge.src, _subset_at(sedge, sedge.src)
    if src_data is None:
        return None
    if sdfg.arrays[src_data].dtype != desc.dtype:
        return None  # the copy into the scalar converts; reading the source direct would skip that
    touched.add(src_data)
    # (3) An in-loop write to the source would make ``i - stride`` read the post-write version.
    if _body_writes(chain, src_data):
        return None
    shifted = copy.deepcopy(src_subset)
    required(shifted).replace({loop_var: loop_var - stride})
    if str(shifted) == str(src_subset):
        return None  # not shifted: a same-iteration copy, no delay to remove
    return src_data, shifted


def entry_value_reads(
    chain: list[SDFGState], accum: str, wsi: int, write_state: SDFGState, post_node: nodes.AccessNode, write_edge: Any
) -> list[tuple[SDFGState, nodes.AccessNode]] | None:
    """Reads seeing the entry value; none observes the update."""
    reads: list[tuple[SDFGState, nodes.AccessNode]] = []
    reachable_from_write = OrderedSet(sdutil.dfs_conditional(write_state, sources=[post_node]))
    written_slot = str(_subset_at(write_edge, post_node))
    for si, st, n in _body_nodes(chain, accum):
        if n is post_node:
            continue
        outs = st.out_edges(n)
        if not outs:
            continue
        if any(e.data is None or e.data.is_empty() for e in outs):
            return None  # an ordering edge OUT of a version the rewrite deletes loses its order
        if si > wsi or (si == wsi and n in reachable_from_write):
            return None  # this read observes the POST-update value: b[i], not b[i - stride]
        if any(str(_subset_at(e, n)) != written_slot for e in outs):
            return None  # reads a different slot than the update writes
        reads.append((st, n))
    if write_state.out_edges(post_node):
        return None  # read AFTER the write (value is b[i]), or an ordering edge we would drop
    return reads


def plan_rotation(
    parent: ControlFlowRegion,
    loop: LoopRegion,
    sdfg: SDFG,
    chain: list[SDFGState],
    accum: str,
    stride: symbolic.SymbolicType,
) -> RotationPlan | None:
    """Validate a delay line and enumerate its rewrite."""
    desc = sdfg.arrays.get(accum)
    if desc is None or not desc.transient or constant_element_count(subsets.Range.from_array(desc), sdfg.facts()) != 1:
        return None

    # (1) written EXACTLY ONCE per iteration -- else a read's value is not this one update's.
    writes = _body_writes(chain, accum)
    if len(writes) != 1:
        return None
    wsi, write_state, post_node, write_edge = writes[0]
    if constant_element_count(_subset_at(write_edge, post_node), sdfg.facts()) != 1:
        return None

    loop_var = symbolic.pystr_to_symbolic(loop.loop_variable)
    chase: list[tuple[SDFGState, nodes.AccessNode]] = [(write_state, post_node)]
    touched: OrderedSet[str] = OrderedSet([accum])
    src_data = shifted = None

    # The stored value may be a computed transient: re-evaluate its producer one iteration back.
    remat = rematerializable_producer(sdfg, chain, accum, loop_var, stride, wsi, write_edge)
    if remat is not None:
        if remat.stage is not None:
            chase.append((write_state, remat.stage))
    else:
        traced = shifted_source(sdfg, chain, desc, loop_var, stride, wsi, write_edge, chase, touched)
        if traced is None:
            return None
        src_data, shifted = traced

    reads = entry_value_reads(chain, accum, wsi, write_state, post_node, write_edge)
    if reads is None:
        return None
    if remat is not None and any(st.in_edges(n) for st, n in reads):
        return None  # an ordering edge INTO the read has no home on the cloned producer

    # (5) nothing after the loop may read the value the deleted update used to leave behind.
    if _read_after_loop(parent, loop, sdfg, accum):
        return None

    # (6) the staging transients the update alone keeps alive must have no other consumer.
    for container in touched:
        if container in (accum, src_data):
            continue
        if sum(len(value_edges(st.out_edges(n))) for _, st, n in _body_nodes(chain, container)) != 1:
            return None
        if _read_after_loop(parent, loop, sdfg, container):
            return None
    return RotationPlan(accum, src_data, shifted, post_node, write_state, chase, reads, list(touched), remat)


def delete_rotation_update(chain: list[SDFGState], plan: RotationPlan) -> None:
    """Drop a delay-line update and its staging nodes."""
    for st, n in plan.chase:
        if n in st.nodes():
            st.remove_node(n)
    # What fed the update is now an access node holding only ordering edges to a write that no longer exists
    for st in chain:
        for n in list(st.nodes()):
            if not isinstance(n, nodes.AccessNode) or n.data not in plan.touched:
                continue
            if st.out_degree(n) == 0 and not value_edges(st.in_edges(n)):
                st.remove_node(n)


def shift_rotation_reads(plan: RotationPlan) -> None:
    """Rewire carried-scalar reads to the source element one stride back."""

    src_data, src_subset = plan.src_data, plan.src_subset
    assert src_data is not None and src_subset is not None  # the caller dispatches on plan.remat
    for st, n in plan.reads:
        new_src = st.add_access(src_data)
        for e in list(st.out_edges(n)):
            if isinstance(e.dst, nodes.AccessNode):
                memlet = mm.Memlet(
                    data=src_data, subset=copy.deepcopy(src_subset), other_subset=copy.deepcopy(_subset_at(e, e.dst))
                )
            else:
                memlet = mm.Memlet(data=src_data, subset=copy.deepcopy(src_subset))
            st.remove_edge(e)
            st.add_edge(new_src, None, e.dst, e.dst_conn, memlet)
        for e in list(st.in_edges(n)):
            st.remove_edge(e)
            st.add_edge(e.src, e.src_conn, new_src, None, copy.deepcopy(e.data))
        st.remove_node(n)


def emit_remat_clone(sdfg: SDFG, st: SDFGState, source: RematSource, hint: str) -> nodes.AccessNode:
    """Build one fresh evaluation of a producer."""

    producer = source.producer
    clone = nodes.Tasklet(
        f"{producer.label}_remat",
        copy.deepcopy(producer.in_connectors),
        copy.deepcopy(producer.out_connectors),
        producer.code.as_string,
        producer.code.language,
    )
    st.add_node(clone)
    for inp in source.inputs:
        if inp.source is None:
            assert inp.container is not None and inp.subset is not None  # the matcher fills one or the other
            st.add_edge(
                st.add_access(inp.container),
                None,
                clone,
                inp.conn,
                mm.Memlet(data=inp.container, subset=copy.deepcopy(inp.subset)),
            )
        else:
            nested = emit_remat_clone(sdfg, st, inp.source, hint)
            st.add_edge(nested, None, clone, inp.conn, mm.Memlet(data=nested.data, subset="0"))
    name, _ = sdfg.add_scalar(f"{hint}_remat", source.dtype, transient=True, find_new_name=True)
    value = st.add_access(name)
    st.add_edge(clone, source.out_conn, value, None, mm.Memlet(data=name, subset="0"))
    return value


def rematerialize_rotation_reads(sdfg: SDFG, plan: RotationPlan) -> None:
    """Replace carried reads by fresh producer evaluations at i-stride."""

    remat = plan.remat
    assert remat is not None  # the caller dispatches on plan.remat
    for st, n in plan.reads:
        value = emit_remat_clone(sdfg, st, remat, plan.accum)
        for e in list(st.out_edges(n)):
            if isinstance(e.dst, nodes.AccessNode):
                memlet = mm.Memlet(data=value.data, subset="0", other_subset=copy.deepcopy(_subset_at(e, e.dst)))
            else:
                memlet = mm.Memlet(data=value.data, subset="0")
            st.remove_edge(e)
            st.add_edge(value, None, e.dst, e.dst_conn, memlet)
        st.remove_node(n)


def try_substitute_rotation(parent: ControlFlowRegion, loop: LoopRegion, sdfg: SDFG, budget: dict[Any, int]) -> bool:
    """Peel one iteration and close one carried delay line."""
    if not loop.loop_variable or loop.inverted or budget.get(loop, 0) <= 0:
        return False
    chain = rotation_body_chain(loop)
    if chain is None:
        return False
    start = loop_analysis.get_init_assignment(loop)
    end = loop_analysis.get_loop_end(loop)
    stride = loop_analysis.get_loop_stride(loop)
    # The peeled iteration's range check reads the stride's sign.
    if start is None or end is None or stride is None or stride == 0 or not stride.is_number:
        return False

    # Deterministic candidate order: body-block order, then node order inside each state.
    candidates = OrderedSet(n.data for st in chain for n in st.nodes() if isinstance(n, nodes.AccessNode))
    for accum in candidates:
        plan = plan_rotation(parent, loop, sdfg, chain, accum, stride)
        if plan is None:
            continue
        # Where the trip count is known, the peeled iteration needs no guard: refuse a loop that never runs.
        trip = constant_trip_count(loop, sdfg)
        if trip is not None and trip < 1:
            return False
        # Probe the peel's only raising step while the SDFG is untouched, so failure
        # leaves it unmodified.
        try:
            symbolic.evaluate(start + stride, sdfg.constants)
        except TypeError:  # a symbolic start or stride
            return False
        if peeled_sizes(loop, loop.sdfg) is None:
            return False
        with memoize_facts(sdfg, active=False):
            # ``LoopPeeling`` names the peeled iteration after the loop, so a second peel on the same loop
            peel_prefix = f"{loop.label}_{loop.loop_variable}"
            if any(b.label.startswith(peel_prefix) for b in loop.sdfg.all_control_flow_blocks()):
                loop.label = unique_block_label(loop.sdfg, loop.label)
            # Delete the dead update before peeling clones the body; shift reads only in the
            # narrowed loop where the shifted read is in range.
            delete_rotation_update(chain, plan)
            LoopPeeling().apply_to(
                sdfg=loop.sdfg, loop=loop, verify=False, options={"count": 1, "begin": True, "guarded": True}
            )
            if plan.remat is None:
                shift_rotation_reads(plan)
            else:
                rematerialize_rotation_reads(sdfg, plan)
        budget[loop] -= 1
        return True
    return False


@properties.make_properties
class LoopCarriedRotationSubstitution(ppl.Pass):
    """Replace loop-carried delay-line scalars by their one-back closed form."""

    CATEGORY: str = "Optimization Preparation"

    peel_limit = properties.Property(
        dtype=int,
        default=4,
        desc="Iterations this pass may peel off one loop, which also bounds the delay "
        "depth a rotation may have (0 disables the pass). Peeling is what makes the "
        "shifted read valid on the first iteration.",
    )

    def __init__(self, peel_limit: int = 4) -> None:
        super().__init__()
        self.peel_limit = peel_limit

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.Nodes | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        if self.peel_limit <= 0:
            return None
        # Fixed point: peeling one delay-line stage exposes the next.
        budget: dict[Any, int] = {}
        count = 0
        while True:
            # The graph stands from here to the rewrite that ends the scan
            with memoize_facts(sdfg):
                for node, _parent in list(sdfg.all_nodes_recursive()):
                    if not isinstance(node, LoopRegion) or loop_analysis.loop_jumps(node):
                        continue
                    budget.setdefault(node, self.peel_limit)
                    if try_substitute_rotation(node.parent_graph, node, sdfg, budget):
                        count += 1
                        break  # SDFG mutated -> restart the scan on a fresh node list
                else:
                    break
        return count or None
