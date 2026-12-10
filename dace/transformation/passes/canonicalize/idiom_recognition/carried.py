# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A loop or map that folds values into an accumulator with an associative, commutative operator becomes ONE Reduce
library node (or a WCR write when the accumulator is indexed by a parallel axis), with: the operator, its identity
(no seed store before it), an optional mask (no guard around it), and the accumulator's prior value folded in when
the program combines with it. Argmax/argmin is a Reduce over (value, index) pairs; find-first is the reduction
"minimum index where predicate holds", kept as its own node FindFirst."""

import ast
import copy
import enum
from dataclasses import dataclass
from typing import Any

import sympy

from dace import SDFG, subsets, symbolic
from dace.frontend.python import astutils
from dace.libraries.standard.nodes.scan import ScanOp
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import BreakBlock, ConditionalBlock, ControlFlowRegion, LoopRegion, ReturnBlock, SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.analysis.recurrence import (
    carried_fold,
    reduction_fold,
    split_fold,
    split_linear_in_carry,
    tasklet_symbolic_output,
)
from dace.transformation.passes.canonicalize.fold_scalar_read_copies import FoldScalarReadCopies
from dace.transformation.passes.canonicalize.fuse_chained_scalar_reductions import FuseChainedScalarReductions
from dace.transformation.passes.canonicalize.idiom_recognition.arg_max_lift import ArgMaxLift
from dace.transformation.passes.canonicalize.idiom_recognition.candidates import candidate_loops
from dace.transformation.passes.canonicalize.idiom_recognition.constant_store_to_logical_reduction import (
    ConstantStoreToLogicalReduction,
)
from dace.transformation.passes.canonicalize.idiom_recognition.fold_combine_into_reduce import FoldCombineIntoReduce
from dace.transformation.passes.canonicalize.idiom_recognition.fold_identity_seed import FoldIdentitySeedIntoReduce
from dace.transformation.passes.canonicalize.idiom_recognition.lift_break_to_find_first import LiftBreakToFindFirst
from dace.transformation.passes.canonicalize.idiom_recognition.lift_loop_carried_reduction import (
    LiftLoopCarriedReduction,
)
from dace.transformation.passes.canonicalize.idiom_recognition.lift_preprocess import LiftPreprocess
from dace.transformation.passes.canonicalize.idiom_recognition.loop_to_conditional_reduce import (
    LoopToConditionalReduce,
)
from dace.transformation.passes.canonicalize.idiom_recognition.mask_guarded_accumulation import (
    MaskGuardedAccumulation,
)
from dace.transformation.passes.loop_to_reduce import LoopToReduce, chase_forward_to_accum, only_read_modify_written

ACC_PREV = "acc_prev"


class Row(enum.Enum):
    """One case of the reduction family: the rewrite a carried value's shape selects.

    The argmax tie rule (a strict guard keeps the first extreme, a non-strict one the last) rides the guard
    for the 12-C rewrite to read off; it needs no row of its own.
    """

    REDUCE = "reduce"
    MASKED_REDUCE = "masked_reduce"
    ARRAY_REDUCE = "array_reduce"
    ARG_REDUCE = "arg_reduce"
    LOGICAL = "logical"
    FIND_FIRST = "find_first"


def classify(c: Carried, siblings: set[str] | None = None) -> Row | None:
    """The reduction row of ``c``'s update shape, or ``None`` when it is no reduction.

    ``siblings`` are the other containers ``c``'s loop carries; passing them batches the sibling lookup once per
    loop instead of re-running the carried analysis per value. A value the body reads beyond its update is a scan
    (task 13). An update the loop variable indexes is elementwise parallel, and an unguarded store of a fresh
    value last-wins: neither folds an accumulator. An opaque guard (``symbol("guard")``) still guards, so a fold
    under it is masked, never plain. A guarded fold into a slice stays an array reduction: the mask row is for
    scalar accumulations, the slice keeps its guard as a conditional WCR write.
    """
    if c.read_in_body:
        return None
    if subset_uses_loopvar(c.loop, c.subset):
        return None
    if is_truth_store(c.update):
        return Row.LOGICAL
    if folds_acc(c.update):
        if not is_singleton(c.subset):
            return Row.ARRAY_REDUCE
        if c.guard is not None:
            return Row.MASKED_REDUCE
        return Row.REDUCE
    if c.guard is None:
        return None
    names = {c.container} | (siblings if siblings is not None else sibling_containers(c))
    if compares_carried(c, names):
        return Row.ARG_REDUCE
    if is_index_record(c) or has_exit_jump(c.loop, c.guard):
        return Row.FIND_FIRST
    return None


def is_truth_store(update: sympy.Basic) -> bool:
    """Whether ``update`` stores a truth constant (``True``/``False``, ``1``/``0``), the logical row's shape."""
    if update is True or update is False:
        return True
    if isinstance(update, sympy.Integer) and int(update) in (0, 1):
        return True
    return update in (sympy.true, sympy.false)


def folds_acc(update: sympy.Basic) -> bool:
    """Whether ``update`` folds the previous value with an associative, commutative operator."""
    if reduction_fold(update, ACC_PREV) is not None:
        return True
    # ``^`` reduces (LoopToReduce lifts it) but is no fold head of ``REDUCE_WCR``.
    return split_fold(update, ACC_PREV, {symbolic.bitwise_xor: "xor"}) is not None


def is_singleton(subset: subsets.Range) -> bool:
    """Whether ``subset`` names one element: a scalar accumulator, not an array slice."""
    try:
        sizes = subset.size()
    except Exception:
        return False
    return bool(sizes) and all(size == 1 for size in sizes)


def compares_carried(carried: Carried, names: set[str] | None = None) -> bool:
    """Whether ``carried``'s guard orders a value against a container the loop carries (the argmax shape).

    Either half of the ``(best, index)`` pair qualifies: the value half compares against its own container,
    the index half against its sibling. An opaque guard never orders, so it is never an argmax. ``names`` are
    the containers the loop carries; passing them batches the sibling lookup once per loop.
    """
    guard = guard_condition(carried)
    if guard is None or not isinstance(guard, sympy.Basic):
        return False
    known = names if names is not None else {carried.container} | sibling_containers(carried)
    conjuncts = guard.args if isinstance(guard, sympy.And) else (guard,)
    for part in conjuncts:
        if isinstance(part, (sympy.StrictGreaterThan, sympy.StrictLessThan, sympy.GreaterThan, sympy.LessThan)):
            try:
                mentioned = {str(symbol) for symbol in part.free_symbols}
            except Exception:
                continue
            if mentioned & known:
                return True
    return False


def guard_condition(carried: Carried) -> sympy.Basic | None:
    """``carried``'s guard with a symbol condition replaced by its definition on the loop's interstate edges."""
    guard = carried.guard
    if not isinstance(guard, sympy.Symbol):
        return guard
    for edge in carried.loop.all_interstate_edges():
        for name, value in (edge.data.assignments or {}).items():
            if name == str(guard):
                try:
                    return symbolic.pystr_to_symbolic(str(value))
                except Exception:
                    return guard
    return guard


def guard_is_opaque(guard: sympy.Basic | None) -> bool:
    """Whether ``guard`` is the opaque fallback for a condition the parser rejected.

    :func:`guard_from_block` spells an unparseable branch condition ``symbol("guard")``, which still guards
    (a fold under it is masked, never plain) but which no member parsing condition text may see. A conjunction
    holding it is opaque too.
    """
    if guard is None:
        return False
    if isinstance(guard, sympy.Symbol):
        return str(guard) == "guard"
    return isinstance(guard, sympy.And) and any(guard_is_opaque(part) for part in guard.args)


def sibling_containers(carried: Carried) -> set[str]:
    """The containers ``carried``'s loop carries besides ``carried`` itself (the argmax index rides one)."""
    # Reads only; the 12-C rewrite batches this per loop instead of once per value.
    return {found.container for found in carried_values(carried.loop)} - {carried.container}


def is_index_record(carried: Carried) -> bool:
    """Whether ``carried`` records the loop variable (the first or last index where a test holds)."""
    var = carried.loop.loop_variable
    if not var or not isinstance(carried.update, sympy.Basic):
        return False
    return var in {str(symbol) for symbol in carried.update.free_symbols}


def has_exit_jump(loop: LoopRegion, guard: sympy.Basic | None = None) -> bool:
    """Whether ``loop``'s body holds a break or return it owns (an early exit records the hit).

    With ``guard``, only an exit under it counts: the record's own guard scopes the search, so a break in an
    unrelated branch does not mark the carried value find-first.
    """
    return exits_under(loop, None, guard)


def exits_under(region: ControlFlowRegion, active: sympy.Basic | None, guard: sympy.Basic | None) -> bool:
    """Whether ``region`` holds a break or return under ``guard`` (any exit when ``guard`` is ``None``).

    ``active`` is the conjunction of the conditional guards around the blocks visited so far; an inner loop
    owns its own exits and is never entered.
    """
    for block in region.nodes():
        if isinstance(block, (BreakBlock, ReturnBlock)):
            if guard is None:
                return True
            if active is not None and (active == guard or (isinstance(active, sympy.And) and guard in active.args)):
                return True
        elif isinstance(block, ConditionalBlock):
            for cond, branch in block.branches:
                inner = guard_from_block(cond) if cond is not None else None
                if exits_under(branch, join_guard(active, inner), guard):
                    return True
        elif isinstance(block, LoopRegion):
            continue  # An inner loop owns its own exits.
        elif isinstance(block, ControlFlowRegion):
            if exits_under(block, active, guard):
                return True
    return False


class ScanRow(enum.Enum):
    """One case of the scan family: the rewrite a carried value's shape selects.

    A value the body never reads is a reduction (task 12 classifies it); every row here needs the
    previous value observed inside the loop. The counter and compaction cursors live as symbols,
    so those rows key on the dataflow shape that observes them: the guarded bump with an in-body
    read (counter) and the guarded fresh scatter at a carried subset (compaction).
    """

    AFFINE = "affine"
    LINEAR_RECURRENCE = "linear_recurrence"
    COUNTER = "counter"
    COMPACTION = "compaction"
    FINITE_STATE = "finite_state"


def classify_scan(c: Carried) -> ScanRow | None:
    """The scan row of ``c``'s update shape, or ``None`` when it is no scan.

    A fold is an affine scan when the body reads it, or when the loop variable moves its subset
    (the array prefix shape, whose only read is its own update). A guarded sum accumulation the
    body reads is a counter: only the counter lift takes guarded bumps. A guarded fresh store at
    a carried cursor is a compaction, and a fresh state advanced by a loop-defined symbol is
    finite-state. An opaque guard (``symbol("guard")``) still guards, so nothing under it is
    affine or linear.
    """
    if not isinstance(c.update, sympy.Basic):
        return None
    if update_ignores_carry(c.update):
        if c.guard is not None:
            if cursor_of(c) is not None:
                return ScanRow.COMPACTION
            return None
        if is_singleton(c.subset) and not subset_uses_loopvar(c.loop, c.subset):
            if state_step_of(c) is not None:
                return ScanRow.FINITE_STATE
        return None
    if c.guard is not None:
        if c.read_in_body and is_sum_fold(c.update) and not subset_uses_loopvar(c.loop, c.subset):
            return ScanRow.COUNTER
        return None
    if folds_acc(c.update):
        if c.read_in_body or subset_uses_loopvar(c.loop, c.subset):
            return ScanRow.AFFINE
        return None
    if split_linear_in_carry(c.update, ACC_PREV) is not None:
        if c.read_in_body or subset_uses_loopvar(c.loop, c.subset):
            return ScanRow.LINEAR_RECURRENCE
    return None


def is_sum_fold(update: sympy.Basic) -> bool:
    """Whether ``update`` adds a step to the previous value (the counter shape ``c + s``)."""
    fold = carried_fold(update, ACC_PREV)
    return fold is not None and fold[0] is ScanOp.SUM


def cursor_of(carried: Carried) -> str | None:
    """The loop-carried symbol ``carried`` is scattered at, or ``None``.

    Compaction writes a fresh value under a guard at a subset naming a symbol the loop carries
    (its cursor: the ``j`` of ``a[j] = b[i]``). The loop variable is never a cursor.
    """
    loopvar = carried.loop.loop_variable
    names = set(carried.subset.free_symbols)
    if loopvar is not None:
        names.discard(loopvar)
    if not names:
        return None
    owned: dict[str, None] = {}
    for edge in carried.loop.all_interstate_edges():
        for target in edge.data.assignments or {}:
            owned[target] = None
    for name in sorted(names):
        if name in owned:
            return name
    return None


def state_step_of(carried: Carried) -> str | None:
    """The loop-defined symbol advancing ``carried``, or ``None``.

    Finite-state advances by a table read the loop materializes (the ``trans_index`` of
    ``state = trans[state, symbols[i]]``): the update is that bare symbol, defined on a loop
    interstate edge from an expression that transitively reads the container.
    """
    update = carried.update
    if not isinstance(update, sympy.Symbol) or str(update) == carried.container:
        return None
    step = str(update)
    if defined_from_container(carried, step):
        return step
    return None


def defined_from_container(carried: Carried, name: str) -> bool:
    """Whether ``name`` is assigned in ``carried``'s loop from the carried container.

    Assignments on the loop's interstate edges only; a step the body tasklets define is the
    13-S tickets' extension. The closure is transitive (``trans_index`` reads ``state_index``,
    which reads ``state``).
    """
    table: dict[str, set[str]] = {}
    for edge in carried.loop.all_interstate_edges():
        for target, value in (edge.data.assignments or {}).items():
            table.setdefault(target, set()).update(assignment_names(str(value)))
    known = {carried.container}
    changed = True
    while changed:
        changed = False
        for target, deps in table.items():
            if target not in known and deps & known:
                known.add(target)
                changed = True
    return name in known


def assignment_names(value: str) -> set[str]:
    """The variable names ``value`` mentions, or empty when it does not parse."""
    try:
        tree = ast.parse(value)
    except SyntaxError:
        return set()
    return {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}


@dataclass(frozen=True)
class Carried:
    """One value a loop carries across its iterations: the container and subset, the update in terms of the previous
    value (``acc_prev``), the guard it runs under, whether the body reads it beyond the update, and the stores
    before (seed) and after (combine) the loop."""

    loop: LoopRegion
    container: str
    subset: subsets.Range
    update: sympy.Basic
    guard: sympy.Basic | None
    read_in_body: bool
    seed: MultiConnectorEdge | None
    combine: MultiConnectorEdge | None


def carried_values(loop: LoopRegion) -> list[Carried]:
    """Return every value ``loop`` carries across iterations, in container order. Reads only."""
    entries = body_entries(loop)
    if not entries:
        return []
    facts = loop.sdfg.facts()
    copies = copy_wires(entries)
    grouped: dict[str, dict[str, Any]] = {}
    for state, guard in entries:
        for node in state.data_nodes():
            for edge in state.in_edges(node):
                if edge.data.is_empty():
                    continue
                found = update_of(state, node, edge, guard, facts, copies, entries)
                if found is None:
                    continue
                final, subset, tasklet, out_conn, update = found
                if update_ignores_carry(update) and guard is None and is_scratch(loop, final, subset):
                    continue
                group = grouped.setdefault(final, {"tasklets": set(), "cands": []})
                group["tasklets"].add(tasklet)
                group["cands"].append((state, guard, subset, tasklet, out_conn, update))
    found_values: list[Carried] = []
    for container in sorted(grouped):
        tasklets = grouped[container]["tasklets"]
        cands = grouped[container]["cands"]
        state, guard, subset, tasklet, out_conn, update = pick_update(cands)
        read = extra_read_in_body(loop, entries, container, tasklets, guard)
        found_values.append(
            Carried(
                loop=loop,
                container=container,
                subset=subset,
                update=update,
                guard=guard,
                read_in_body=read,
                seed=find_seed(loop, container),
                combine=find_combine(loop, container),
            )
        )
    return found_values


def body_entries(loop: LoopRegion) -> list[tuple[SDFGState, sympy.Basic | None]]:
    """Every body state of ``loop`` with the guard it runs under (``None`` when unconditional)."""
    found: list[tuple[SDFGState, sympy.Basic | None]] = []
    walk_region(loop, None, found)
    return found


def walk_region(
    region: ControlFlowRegion, guard: sympy.Basic | None, found: list[tuple[SDFGState, sympy.Basic | None]]
) -> None:
    """Append ``(state, guard)`` for every state directly or conditionally in ``region``."""
    for block in region.nodes():
        if isinstance(block, SDFGState):
            found.append((block, join_guard(guard, edge_guard(block))))
        elif isinstance(block, ConditionalBlock):
            for cond, branch in block.branches:
                # An else branch (``cond`` None) runs when no guard holds: keep it unguarded.
                inner = guard_from_block(cond) if cond is not None else None
                walk_region(branch, join_guard(guard, inner), found)
        elif isinstance(block, LoopRegion):
            continue  # An inner loop carries its own values; task 15 reads those.
        elif isinstance(block, ControlFlowRegion):
            walk_region(block, guard, found)


def edge_guard(state: SDFGState) -> sympy.Basic | None:
    """The interstate condition guarding ``state`` in its parent region, if it has exactly one."""
    parent = state.parent_graph
    incoming = [edge for edge in parent.in_edges(state) if not edge.data.is_unconditional()]
    if len(incoming) != 1:
        return None
    try:
        return incoming[0].data.condition_sympy()
    except Exception:
        return guard_from_block(incoming[0].data.condition)


def guard_from_block(cond: Any) -> sympy.Basic | None:
    """A branch condition as SymPy, falling back to an opaque symbol when it does not parse."""
    try:
        text = cond.as_string
    except AttributeError:
        text = str(cond)
    if text is None or str(text).strip() in ("", "1", "True", "true"):
        return None
    try:
        return symbolic.pystr_to_symbolic(str(text))
    except Exception:
        return symbolic.pystr_to_symbolic("guard")


def join_guard(first: sympy.Basic | None, second: sympy.Basic | None) -> sympy.Basic | None:
    """The conjunction of two guards, either of which may be absent."""
    if first is None:
        return second
    if second is None:
        return first
    return sympy.And(first, second)


def update_of(
    state: SDFGState,
    node: nodes.AccessNode,
    edge: MultiConnectorEdge,
    guard: sympy.Basic | None,
    facts: Any,
    copies: dict[str, tuple[str, Any]],
    entries: list[tuple[SDFGState, sympy.Basic | None]],
) -> tuple[str, subsets.Range, nodes.Tasklet, str, sympy.Basic] | None:
    """The carried update behind a write edge: ``(container, subset, tasklet, connector, update)``."""
    subset = edge.data.subset
    try:
        chased = chase_forward_to_accum(state, state.sdfg, node, subset, facts)
        final, final_subset = chased[0], chased[1]
    except Exception:
        final, final_subset = node.data, subset
    final, final_subset = resolve_wire(final, final_subset, copies)
    walked = walk_back_to_tasklet(state, edge, entries)
    if walked is None:
        return None
    tasklet, out_conn = walked
    expr = tasklet_symbolic_output(tasklet, out_conn)
    if expr is None:
        expr = rough_update(tasklet, out_conn)
    if expr is None:
        return None
    fed = single_input_edge(state, tasklet)
    if fed is not None and is_forwarded_copy(expr, state, tasklet) and computed_behind(entries, state, fed):
        return None  # Staging copy: the compute edge in another state reports this value.
    acc_names = {node.data, final}
    update = substitute_inputs(expr, state, tasklet, acc_names)
    if update is None:
        return None
    return final, single_range(final_subset), tasklet, out_conn, update


def walk_back_to_tasklet(
    state: SDFGState, edge: MultiConnectorEdge, entries: list[tuple[SDFGState, sympy.Basic | None]]
) -> tuple[nodes.Tasklet, str] | None:
    """The computing tasklet behind a write edge, through transient copies, assign-copies and maps."""
    current = edge
    seen: dict[int, None] = {}
    while True:
        while isinstance(current.src, (nodes.AccessNode, nodes.MapExit)):
            if id(current.src) in seen:
                return None
            seen[id(current.src)] = None
            preds = [pred for pred in state.in_edges(current.src) if not pred.data.is_empty()]
            if len(preds) != 1:
                return None
            current = preds[0]
        if not isinstance(current.src, nodes.Tasklet) or current.src_conn is None:
            return None
        tasklet = current.src
        if id(tasklet) in seen:
            return None
        seen[id(tasklet)] = None
        stepped = step_through_assign_copy(state, tasklet, current.src_conn, entries)
        if stepped is None:
            return tasklet, current.src_conn
        current = stepped


def step_through_assign_copy(
    state: SDFGState, tasklet: nodes.Tasklet, out_conn: str, entries: list[tuple[SDFGState, sympy.Basic | None]]
) -> MultiConnectorEdge | None:
    """The input edge feeding a pure ``out = inp`` copy from a staging transient, else ``None``."""
    expr = tasklet_symbolic_output(tasklet, out_conn)
    if expr is None:
        expr = rough_update(tasklet, out_conn)
    if expr is None:
        return None
    fed = single_input_edge(state, tasklet)
    if fed is None or fed.dst_conn is None:
        return None
    try:
        if expr != symbolic.pystr_to_symbolic(fed.dst_conn):
            return None
    except Exception:
        return None
    src = fed.src
    if not isinstance(src, nodes.AccessNode):
        return None
    desc = state.sdfg.arrays.get(src.data)
    if desc is None or not desc.transient:
        return None  # A genuine store of an input value (argmax keeps the larger one).
    if not computed_behind(entries, state, fed):
        return None  # The copy stages an input (``best = a[i]``), it is the update.
    return fed


def single_input_edge(state: SDFGState, tasklet: nodes.Tasklet) -> MultiConnectorEdge | None:
    """The input edge of a one-in one-out tasklet, else ``None``."""
    ins = [edge for edge in state.in_edges(tasklet) if not edge.data.is_empty()]
    outs = [edge for edge in state.out_edges(tasklet) if not edge.data.is_empty()]
    if len(ins) != 1 or len(outs) != 1 or ins[0].dst_conn is None:
        return None
    return ins[0]


def computed_behind(
    entries: list[tuple[SDFGState, sympy.Basic | None]], state: SDFGState, edge: MultiConnectorEdge
) -> bool:
    """Whether the value behind ``edge`` is computed by a tasklet, across the loop's body states."""
    current_state, current = state, edge
    seen: dict[tuple[int, str], None] = {}
    for hop in range(8):
        src = current.src
        if isinstance(src, nodes.Tasklet):
            return True
        if not isinstance(src, nodes.AccessNode):
            return False
        key = (id(current_state), src.data)
        if key in seen:
            return False
        seen[key] = None
        preds = [pred for pred in current_state.in_edges(src) if not pred.data.is_empty()]
        if len(preds) == 1:
            current = preds[0]
            continue
        if preds:
            return False
        hopping = [
            (other, other_edge)
            for other, guard in entries
            if other is not current_state
            for other_edge in in_edges_of(other, src.data)
        ]
        if len(hopping) != 1:
            return False
        current_state, current = hopping[0]
    return False


def in_edges_of(state: SDFGState, name: str) -> list[MultiConnectorEdge]:
    """Every non-empty in-edge to an access node called ``name`` in ``state``."""
    found: list[MultiConnectorEdge] = []
    for node in state.data_nodes():
        if node.data == name:
            found.extend([edge for edge in state.in_edges(node) if not edge.data.is_empty()])
    return found


def is_forwarded_copy(expr: sympy.Basic, state: SDFGState, tasklet: nodes.Tasklet) -> bool:
    """Whether ``expr`` merely forwards the single input connector of ``tasklet``."""
    fed = single_input_edge(state, tasklet)
    if fed is None or fed.dst_conn is None:
        return False
    try:
        return expr == symbolic.pystr_to_symbolic(fed.dst_conn)
    except Exception:
        return False


def copy_wires(entries: list[tuple[SDFGState, sympy.Basic | None]]) -> dict[str, tuple[str, Any]]:
    """Map each staging transient to the ``(container, subset)`` a pure copy stores it to.

    Only copies into a container the body reads back are staging: a pure copy into a write-only
    container is a genuine store (the scan's ``a[i] = s``), not the accumulator's copy chain.
    """
    reads: dict[str, None] = {}
    for state, guard in entries:
        for node in state.data_nodes():
            if any(not edge.data.is_empty() for edge in state.out_edges(node)):
                reads[node.data] = None
    wires: dict[str, tuple[str, Any]] = {}
    for state, guard in entries:
        for tasklet in [node for node in state.nodes() if isinstance(node, nodes.Tasklet)]:
            fed = single_input_edge(state, tasklet)
            if fed is None:
                continue
            outs = [edge for edge in state.out_edges(tasklet) if not edge.data.is_empty()]
            if len(outs) != 1 or fed.dst_conn is None or outs[0].src_conn is None:
                continue
            if not isinstance(fed.src, nodes.AccessNode) or not isinstance(outs[0].dst, nodes.AccessNode):
                continue
            if outs[0].dst.data not in reads:
                continue
            desc = state.sdfg.arrays.get(fed.src.data)
            if desc is None or not desc.transient:
                continue
            expr = tasklet_symbolic_output(tasklet, outs[0].src_conn)
            if expr is None:
                expr = rough_update(tasklet, outs[0].src_conn)
            if expr is None:
                continue
            try:
                forwards = expr == symbolic.pystr_to_symbolic(fed.dst_conn)
            except Exception:
                continue
            if forwards:
                wires.setdefault(fed.src.data, (outs[0].dst.data, outs[0].data.subset))
    return wires


def resolve_wire(name: str, subset: Any, copies: dict[str, tuple[str, Any]]) -> tuple[str, Any]:
    """Follow staging copies to the container the value lands in."""
    seen: dict[str, None] = {}
    while name in copies and name not in seen:
        seen[name] = None
        name, subset = copies[name]
    return name, subset


def rough_update(tasklet: nodes.Tasklet, out_conn: str) -> sympy.Basic | None:
    """The tasklet's ``out_conn = rhs`` as SymPy, for bodies (``max``, ``min``) the straight-line proof declines."""
    try:
        tree = ast.parse(tasklet.code.as_string or "")
    except SyntaxError:
        return None
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            if stmt.targets[0].id == out_conn:
                try:
                    return symbolic.pystr_to_symbolic(astutils.unparse(stmt.value))
                except Exception:
                    return None
    return None


def substitute_inputs(
    expr: sympy.Basic, state: SDFGState, tasklet: nodes.Tasklet, acc_names: set[str]
) -> sympy.Basic | None:
    """``expr`` with each input connector replaced by ``acc_prev`` (accumulator) or its array name."""
    prev = symbolic.pystr_to_symbolic(ACC_PREV)
    repl: dict[sympy.Basic, sympy.Basic] = {}
    for edge in state.in_edges(tasklet):
        if edge.data.is_empty() or edge.dst_conn is None:
            continue
        try:
            key = symbolic.pystr_to_symbolic(edge.dst_conn)
        except Exception:
            continue
        if source_in_acc(state, edge, acc_names):
            repl[key] = prev
        else:
            outer = outer_source(state, edge)
            name = outer.data if isinstance(outer, nodes.AccessNode) else edge.dst_conn
            try:
                repl[key] = symbolic.pystr_to_symbolic(str(name))
            except Exception:
                continue
    try:
        result = expr.xreplace(repl)
    except Exception:
        return None
    if isinstance(result, sympy.Basic):
        return result
    try:
        return symbolic.pystr_to_symbolic(str(result))
    except Exception:
        return None


def source_in_acc(state: SDFGState, edge: MultiConnectorEdge, acc_names: set[str]) -> bool:
    """Whether a tasklet input reads the accumulator: directly, through staging, or through a map."""
    src = edge.src
    if isinstance(src, nodes.AccessNode) and src.data in acc_names:
        return True
    if isinstance(src, nodes.AccessNode):
        desc = state.sdfg.arrays.get(src.data)
        if desc is not None and desc.transient:
            preds = [pred for pred in state.in_edges(src) if not pred.data.is_empty()]
            if len(preds) == 1 and isinstance(preds[0].src, nodes.AccessNode) and preds[0].src.data in acc_names:
                return True
    outer = outer_source(state, edge)
    return isinstance(outer, nodes.AccessNode) and outer.data in acc_names


def outer_source(state: SDFGState, edge: MultiConnectorEdge) -> nodes.Node:
    """The outermost node feeding an edge, through map scopes to the array outside."""
    try:
        path = state.memlet_path(edge)
    except Exception:
        return edge.src
    if not path:
        return edge.src
    return path[0].src


def single_range(subset: Any) -> subsets.Range:
    """``subset`` as a Range, defaulting a scalar write to one element."""
    if isinstance(subset, subsets.Range):
        return copy.deepcopy(subset)
    return subsets.Range([(0, 0, 1)])


def update_ignores_carry(update: sympy.Basic) -> bool:
    """Whether ``update`` never reads the previous value."""
    prev = symbolic.pystr_to_symbolic(ACC_PREV)
    return prev not in update.free_symbols


def subset_uses_loopvar(loop: LoopRegion, subset: subsets.Range) -> bool:
    """Whether ``subset`` indexes the loop variable, so each iteration owns its element."""
    var = loop.loop_variable
    return bool(var) and var in subset.free_symbols


def is_scratch(loop: LoopRegion, container: str, subset: subsets.Range) -> bool:
    """Whether an unguarded pure-input update is per-iteration scratch, not a carry.

    Either each iteration owns its element (a loop-indexed store) or the value never leaves its
    staging transient. Rotation-style delay lines match this shape too; task 15 refines that row.
    """
    if subset_uses_loopvar(loop, subset):
        return True
    desc = loop.sdfg.arrays.get(container)
    return desc is not None and desc.transient


def pick_update(
    cands: list[tuple[SDFGState, sympy.Basic | None, subsets.Range, nodes.Tasklet, str, sympy.Basic]],
) -> tuple[SDFGState, sympy.Basic | None, subsets.Range, nodes.Tasklet, str, sympy.Basic]:
    """The representative update: the first that folds the previous value, else the first found."""
    prev = symbolic.pystr_to_symbolic(ACC_PREV)
    for cand in cands:
        if prev in cand[5].free_symbols:
            return cand
    return cands[0]


def extra_read_in_body(
    loop: LoopRegion,
    entries: list[tuple[SDFGState, sympy.Basic | None]],
    container: str,
    updater_tasklets: set[nodes.Tasklet],
    guard: sympy.Basic | None,
) -> bool:
    """Whether ``container`` is read in ``loop`` beyond its own updates (a scan reads it, a reduction does not)."""
    if only_read_modify_written(loop, container):
        return False
    for state, block_guard in entries:
        for node in state.data_nodes():
            if node.data != container:
                continue
            for edge in state.out_edges(node):
                if edge.data.is_empty():
                    continue
                if not reaches_only_updates(state, edge, updater_tasklets):
                    return True
    # A guarded update's own guard may read the carrier (argmax compares against it).
    if guard is not None:
        return False
    return container in loop_analysis.control_reads(loop)


def reaches_only_updates(state: SDFGState, edge: MultiConnectorEdge, updater_tasklets: set[nodes.Tasklet]) -> bool:
    """Whether everything a read reaches, through staging copies and maps, updates the container."""
    stack: list[Any] = [edge.dst]
    seen: dict[int, None] = {}
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen[id(node)] = None
        if isinstance(node, nodes.Tasklet):
            if node not in updater_tasklets:
                return False
            continue
        if isinstance(node, (nodes.MapEntry, nodes.MapExit)):
            outs = [out for out in state.out_edges(node) if not out.data.is_empty()]
            if not outs:
                return False
            stack.extend([out.dst for out in outs])
            continue
        if not isinstance(node, nodes.AccessNode):
            return False
        outs = [out for out in state.out_edges(node) if not out.data.is_empty()]
        if not outs:
            return False
        stack.extend([out.dst for out in outs])
    return True


def find_seed(loop: LoopRegion, container: str) -> MultiConnectorEdge | None:
    """The write of ``container`` in the state before ``loop``, if its parent has one."""
    parent = loop.parent_graph
    if parent is None:
        return None
    for edge in parent.in_edges(loop):
        pred = edge.src
        if isinstance(pred, SDFGState):
            for data_edge in pred.edges():
                if (
                    isinstance(data_edge.dst, nodes.AccessNode)
                    and data_edge.dst.data == container
                    and not data_edge.data.is_empty()
                ):
                    return data_edge
    return None


def find_combine(loop: LoopRegion, container: str) -> MultiConnectorEdge | None:
    """The read of ``container`` in the state after ``loop``, if its parent has one."""
    parent = loop.parent_graph
    if parent is None:
        return None
    for edge in parent.out_edges(loop):
        succ = edge.dst
        if isinstance(succ, SDFGState):
            for data_edge in succ.edges():
                if (
                    isinstance(data_edge.src, nodes.AccessNode)
                    and data_edge.src.data == container
                    and not data_edge.data.is_empty()
                ):
                    return data_edge
    return None


class LiftReductions(ppl.Pass):
    """Lift every loop-carried reduction the analysis finds, one row at a time.

    For every loop, :func:`carried_values` plus :func:`classify` decide the row; the pre-steps (chained
    re-association, and the standalone normalization the row rewrites need) run once; then each planned row's
    member rewrite runs whole-SDFG. Whole-SDFG dispatch re-matches on the current graph, so planning on the
    pre-normalization IR stays safe and no loop handle goes stale across rewrites. When the raw plan is empty
    the pass folds scalar copies once and plans again: the array row reads through them. A pass that plans
    nothing leaves the SDFG unchanged. No call site yet: the S-tickets wire each row in and replace each
    delegation with the row's native rewrite.
    """

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything | ppl.Modifies.States

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & ppl.Modifies.CFG)

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: how many rewrites and normalizations ran, or ``None`` when nothing was planned."""
        planned = self.reduction_plan(sdfg, pipeline_results)
        folded = 0
        if not planned:
            # The array row reads through scalar copies (the prefix the array member's tests apply), which
            # hide the carried update from the plan: fold once and look again before giving up.
            folded = FoldScalarReadCopies().apply_pass(sdfg, pipeline_results) or 0
            if folded:
                planned = self.reduction_plan(sdfg, pipeline_results)
        if not planned:
            return folded or None
        rows = {row for _, _, row in planned}
        lifted = folded
        # A guard on a coefficient becomes a masked read before the reductions lift, as in recognize. An opaque
        # guard never parses, so the masked member (which parses condition text itself) is skipped when any
        # planned masked row guards opaquely; the row's other members refuse such shapes on their own.
        masked = [value for _, value, row in planned if row is Row.MASKED_REDUCE]
        if masked and not any(guard_is_opaque(value.guard) for value in masked):
            lifted += MaskGuardedAccumulation().apply_pass(sdfg, pipeline_results) or 0
        if Row.REDUCE in rows:
            lifted += FuseChainedScalarReductions().apply_pass(sdfg, pipeline_results) or 0
            lifted += self.lift_plain(sdfg, pipeline_results)
        if Row.ARG_REDUCE in rows:
            lifted += ArgMaxLift().apply_pass(sdfg, pipeline_results) or 0
        if Row.MASKED_REDUCE in rows:
            lifted += LoopToConditionalReduce().apply_pass(sdfg, pipeline_results) or 0
        if Row.ARRAY_REDUCE in rows:
            lifted += self.lift_array(sdfg, pipeline_results)
        if Row.LOGICAL in rows:
            lifted += ConstantStoreToLogicalReduction().apply_pass(sdfg, pipeline_results) or 0
        if Row.FIND_FIRST in rows:
            lifted += LiftBreakToFindFirst().apply_pass(sdfg, pipeline_results) or 0
        # The seed and combine folds normalize the Reduce a row rewrite creates, in the same pass.
        if rows & {Row.REDUCE, Row.ARG_REDUCE}:
            lifted += FoldIdentitySeedIntoReduce().apply_pass(sdfg, pipeline_results) or 0
            lifted += FoldCombineIntoReduce().apply_pass(sdfg, pipeline_results) or 0
        return lifted or None

    def reduction_plan(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> list[tuple[LoopRegion, Carried, Row]]:
        """Every ``(loop, carried value, row)`` with a reduction row, outer loops first. Reads only."""
        planned: list[tuple[LoopRegion, Carried, Row]] = []
        for entry in candidate_loops(sdfg, pipeline_results):
            loop = entry.loop
            if not loop.loop_variable:
                continue
            values = carried_values(loop)
            siblings = {value.container for value in values}
            for value in values:
                row = classify(value, siblings=siblings - {value.container})
                if row is not None:
                    planned.append((loop, value, row))
        return planned

    def lift_plain(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int:
        """Lift scalar accumulations, normalizing first when the matcher refuses the raw shape.

        Standalone SDFGs lack the pipeline stages ahead of recognize that shape the augassign bodies
        ``LoopToReduce`` matches, so a refused first attempt retries after ``LiftPreprocess``.
        """
        lifted = LoopToReduce().apply_pass(sdfg, pipeline_results) or 0
        if lifted:
            return lifted
        preprocessed = LiftPreprocess().apply_pass(sdfg, pipeline_results) or 0
        lifted += preprocessed
        if preprocessed:
            lifted += LoopToReduce().apply_pass(sdfg, pipeline_results) or 0
        return lifted

    def lift_array(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int:
        """Lift in-place array reductions to WCR, folding the scalar copies the member's matcher reads through."""
        lifted = FoldScalarReadCopies().apply_pass(sdfg, pipeline_results) or 0
        lifted += LiftLoopCarriedReduction().apply_pass(sdfg, pipeline_results) or 0
        return lifted
