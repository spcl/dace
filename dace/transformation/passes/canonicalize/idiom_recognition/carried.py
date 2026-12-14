# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A loop or map that folds values into an accumulator with an associative, commutative operator becomes ONE Reduce
library node (or a WCR write when the accumulator is indexed by a parallel axis), with: the operator, its identity
(no seed store before it), an optional mask (no guard around it), and the accumulator's prior value folded in when
the program combines with it. Argmax/argmin is a Reduce over (value, index) pairs; find-first is the reduction
"minimum index where predicate holds", kept as its own node FindFirst."""

from __future__ import annotations

import ast
import copy
import enum
from dataclasses import dataclass
from typing import Any

import numpy as np
import sympy

from dace import SDFG, Memlet, data, dtypes, properties, subsets, symbolic
from dace.frontend.operations import detect_reduction_type
from dace.frontend.python import astutils
from dace.libraries.standard.nodes.reduce import Reduce
from dace.libraries.standard.nodes.scan import ScanOp
from dace.optionals import required
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.narrowing import as_range
from dace.sdfg.sdfg import InterstateEdge
from dace.sdfg.state import (
    BreakBlock,
    ConditionalBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    ReturnBlock,
    SDFGState,
)
from dace.sdfg.tasklet_utils import copy_input_connector, tasklet_assignment
from dace.sdfg.utils import enclosing_loops, scalar_like, value_edges
from dace.subsets import Subset
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow.wcr_conversion import AugAssignToWCR
from dace.transformation.interstate.loop_to_map import Refusal
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.analysis.recurrence import (
    carried_fold,
    fold_identity,
    reduction_fold,
    split_fold,
    split_linear_in_carry,
    tasklet_symbolic_output,
)
from dace.transformation.passes.canonicalize.forward_to_element import assigned_value
from dace.transformation.passes.canonicalize.idiom_recognition.arg_max_lift import ArgReductionLift
from dace.transformation.passes.canonicalize.idiom_recognition.candidates import (
    candidate_loops,
    index_loops,
    plan_rows,
)
from dace.transformation.passes.canonicalize.idiom_recognition.find_first import FindFirstLift
from dace.transformation.passes.canonicalize.idiom_recognition.lift_preprocess import LiftPreprocess
from dace.transformation.passes.canonicalize.idiom_recognition.masked import mask_guards
from dace.transformation.passes.canonicalize.value_forwarding import ForwardValues
from dace.transformation.passes.loop_to_reduce import (
    accumulator_copies_to_wcr,
    chase_forward_to_accum,
    lift_scalar_reductions,
    map_tasklet_augassign_candidates,
    only_read_modify_written,
)
from dace.transformation.passes.parallelization.parallelize_loops import loop_parallelizes, rescuing_wcr

__all__ = [
    "ACC_PREV",
    "FOLDABLE_OPS",
    "Carried",
    "ChainStep",
    "LiftReductions",
    "ReductionPhase",
    "Row",
    "ScanRow",
    "accumulation_step",
    "all_convertible",
    "apply_fusion",
    "assignment_names",
    "binop_op",
    "body_entries",
    "bounds_are_concrete",
    "carried_update",
    "carried_values",
    "chain_head",
    "chain_is_clean",
    "chain_through",
    "chase_write_to_accum",
    "classify",
    "classify_scan",
    "collect_chains",
    "compares_carried",
    "computed_behind",
    "convert_updates",
    "copy_wires",
    "cursor_of",
    "defined_from_container",
    "edge_guard",
    "exits_under",
    "extra_read_in_body",
    "find_combine",
    "find_seed",
    "folds_acc",
    "fuse_chained_increments",
    "fuse_chained_state",
    "guard_condition",
    "guard_from_block",
    "guard_is_opaque",
    "has_exit_jump",
    "in_edges_of",
    "is_forwarded_copy",
    "is_index_record",
    "is_scratch",
    "is_singleton",
    "is_sum_fold",
    "is_truth_store",
    "join_guard",
    "outer_source",
    "pick_update",
    "reaches_only_updates",
    "resolve_wire",
    "rough_update",
    "same_reduction",
    "sibling_containers",
    "single_input_edge",
    "single_range",
    "source_in_acc",
    "state_step_of",
    "step_through_assign_copy",
    "subset_uses_loopvar",
    "substitute_inputs",
    "update_ignores_carry",
    "update_of",
    "walk_back_to_tasklet",
    "walk_region",
]

ACC_PREV = "acc_prev"


class Row(enum.Enum):
    """One case of the reduction family: the rewrite a carried value's shape selects.

    The argmax tie rule (a strict guard keeps the first extreme, a non-strict one the last) rides the guard;
    it needs no row of its own.
    """

    REDUCE = "reduce"
    MASKED_REDUCE = "masked_reduce"
    ARRAY_REDUCE = "array_reduce"
    ARG_REDUCE = "arg_reduce"
    LOGICAL = "logical"
    FIND_FIRST = "find_first"


class ReductionPhase(enum.Enum):
    """One pipeline position of the reduction family."""

    ALL = "all"
    MASK_GUARDS = "mask_guards"
    SCALARS = "scalars"
    ARG_REDUCTIONS = "arg_reductions"
    ACCUMULATOR_CHAINS = "accumulator_chains"
    FIND_FIRST = "find_first"


def classify(c: Carried, siblings: set[str] | None = None) -> Row | None:
    """The reduction row of ``c``'s update shape, or ``None`` when it is no reduction.

    ``siblings`` are the other containers ``c``'s loop carries; passing them batches the sibling lookup once per
    loop. A value the body reads beyond its update is a scan. An update the loop variable indexes is elementwise parallel, and an unguarded store of a fresh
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


#: The write-conflict resolution of a store of each truth value.
LOGICAL_WCR = {True: "lambda a, b: a or b", False: "lambda a, b: a and b"}


def stored_truth(tasklet: nodes.Tasklet) -> bool | None:
    """The truth value a tasklet ``out = True`` (``False``, ``1``, ``0``) with no inputs stores, else ``None``."""
    if tasklet.code.language != dtypes.Language.Python or tasklet.in_connectors:
        return None
    body = tasklet.code.code
    if len(body) != 1 or not isinstance(body[0], ast.Assign) or not isinstance(body[0].value, ast.Constant):
        return None
    value = body[0].value.value
    return bool(value) if value in (True, False) and type(value) in (bool, int) else None


def constant_stores(loop: LoopRegion) -> dict[str, list[tuple[Any, bool | None]]]:
    """Per container, every value store into it in ``loop``: ``(edge, truth)``, ``truth`` ``None`` for a store that is
    not a lone truth constant."""
    found: dict[str, list[tuple[Any, bool | None]]] = {}
    for state in loop.states():
        for node in state.data_nodes():
            for edge in state.in_edges(node):
                if edge.data.is_empty():
                    continue
                truth = stored_truth(edge.src) if isinstance(edge.src, nodes.Tasklet) else None
                found.setdefault(node.data, []).append((edge, None if edge.data.wcr else truth))
    return found


def logical_truth(name: str, stores: list[tuple[Any, bool | None]], read: set[str]) -> bool | None:
    """The truth value every store of ``name`` writes, or ``None`` when it is read in the loop or a store writes
    something else (a lone non-truth value or a varying element stays a plain store)."""
    if name in read:
        return None
    truths = {store[1] for store in stores}
    if len(truths) != 1:
        return None
    return next(iter(truths))


def logical_scatters(stores: list[tuple[Any, bool | None]], moving: set[str]) -> bool:
    """Whether a store hits a moving element: a store the counter indexes hits its own element per iteration (no
    conflict to resolve), and one through a symbol the body assigns, or an indirect one, is a scatter."""
    for edge, stored_truth_value in stores:
        if edge.data.dynamic:
            return True
        if {str(symbol) for symbol in edge.data.subset.free_symbols} & moving:
            return True
    return False


def convert_logical(loop: LoopRegion) -> int:
    """Turn the truth-constant stores ``loop``'s counter does not index into logical reductions; how many converted.

    Each store writes the same value, so iteration order does not matter, and an iteration whose guard fails writes
    nothing: as the write-conflict resolution the store means the same in a sequential loop, and the loop lift reads
    it as a reduction instead of a conflict.
    """
    read = {
        node.data
        for state in loop.states()
        for node in state.data_nodes()
        if any(not edge.data.is_empty() for edge in state.out_edges(node))
    }
    read |= loop_analysis.control_reads(loop)
    moving = {loop.loop_variable} | {name for edge in loop.all_interstate_edges() for name in edge.data.assignments}
    converted = 0
    for name, stores in constant_stores(loop).items():
        truth = logical_truth(name, stores, read)
        if truth is None or logical_scatters(stores, moving):
            continue
        for edge, stored_truth_value in stores:
            edge.data.wcr = LOGICAL_WCR[truth]
        converted += 1
    return converted


def lift_logical(sdfg: SDFG) -> int:
    """Turn every loop's truth-constant stores into logical reductions; how many converted."""
    return sum(convert_logical(entry.loop) for entry in index_loops(sdfg) if entry.loop.loop_variable)


def lift_masked(sdfg: SDFG, pipeline_results: dict[str, Any]) -> int:
    """Lower every guarded reduction ``if cond: acc = acc OP expr`` to an unconditional masked one; how many.

    The mask ``expr if cond else IDENTITY(OP)`` is spliced before the update, which stays its own tasklet:
    the scalar-reduction row keys off a fused tasklet's top-level ``OP`` and would drop the mask. The reduction
    stages then lift the unconditional masked update to a tree reduction instead of one atomic per passing
    iteration.
    """
    rewritten = 0
    for entry in candidate_loops(sdfg, pipeline_results):
        sd, region = entry.owner, entry.loop
        if not region.loop_variable:
            continue
        # Stale-snapshot guard.
        if region.parent_graph is None or region not in region.parent_graph.nodes():
            continue
        match = conditional_match(region, sd)
        if match is None or not hoist_is_trap_free(region, match.true_state, sd):
            continue
        # The rewrite strips the body's interstate assignments, so the hoisted state must not read one.
        assigned = {name for edge in region.all_interstate_edges() for name in edge.data.assignments}
        if assigned & match.true_state.free_symbols or read_elsewhere(sd, assigned, match.cond_block):
            continue
        # An assignment past the block reaches the next iteration's guard, which the rewrite cannot carry.
        if any(edge.data.assignments for edge in region.dfs_edges(match.cond_block)):
            continue
        if rewrite_masked(match, sd):
            rewritten += 1
    return rewritten


@dataclass(frozen=True)
class MaskedMatch:
    """One guarded scalar accumulation: its loop, conditional block, update tasklet, and fold identity."""

    loop: LoopRegion
    cond_block: ConditionalBlock
    true_branch: ControlFlowRegion
    true_state: SDFGState
    cond_codeblock: properties.CodeBlock
    acc_name: str
    upd_tasklet: nodes.Tasklet
    acc_in_conn: str
    addend_in_conn: str
    out_conn: str
    op_str: str
    identity_value: object


def fold_operator(tasklet: nodes.Tasklet, acc_conn: str, addend_conn: str) -> tuple[str, str] | None:
    """``(out, op)`` of a tasklet ``out = acc OP addend``, ``op`` one of ``+ - *``: ``acc + x``, ``acc - x``
    or ``acc * x`` (:func:`~recurrence.carried_fold`), either way round where the operator commutes."""
    if len(tasklet.out_connectors) != 1:
        return None
    out_conn = next(iter(tasklet.out_connectors))
    expr = tasklet_symbolic_output(tasklet, out_conn)
    fold = None if expr is None else carried_fold(expr, acc_conn)
    if fold is None:
        return None
    op, rest = fold
    addend = symbolic.pystr_to_symbolic(addend_conn)
    if op is ScanOp.SUM and rest in (addend, -addend):
        return out_conn, "+" if rest == addend else "-"
    if op is ScanOp.PRODUCT and rest == addend:
        return out_conn, "*"
    return None


def names_seen_outside(state: SDFGState, sdfg: SDFG) -> dict[str, None]:
    """The data and symbols ``sdfg`` names outside ``state``'s writes: other states' access nodes, interstate edges,
    region conditions, and ``state``'s own sources."""
    seen = [dn.data for st in sdfg.states() if st is not state for dn in st.data_nodes()]
    seen += [s for e in sdfg.all_interstate_edges(recursive=True) for s in e.data.free_symbols]
    seen += [
        s
        for r in sdfg.all_control_flow_regions(recursive=True)
        for c in r.get_meta_codeblocks()
        for s in c.get_free_symbols()
    ]
    seen += [dn.data for dn in state.data_nodes() if state.in_degree(dn) == 0]
    return dict.fromkeys(seen)


def conditional_match(loop: LoopRegion, sdfg: SDFG) -> MaskedMatch | None:
    """The guarded scalar accumulation of ``loop`` -- one conditional block, one folded update -- else ``None``."""
    guarded = guarded_state(loop)
    if guarded is None:
        return None
    cb, cond_codeblock, true_branch, true_state = guarded
    acc = masked_accumulator(true_state, sdfg)
    if acc is None:
        return None
    acc_name, sink = acc
    upd_tasklet = find_update_tasklet(true_state, sink)
    if upd_tasklet is None:
        return None
    # Which tasklet input is the accumulator and which the addend, by the source each traces back to.
    in_edges = value_edges(true_state.in_edges(upd_tasklet))
    if len(in_edges) != 2:
        return None
    acc_in_conn = None
    addend_in_conn = None
    for e in in_edges:
        src_an = trace_back_to_source(true_state, e.src)
        if src_an is not None and src_an.data == acc_name:
            acc_in_conn = e.dst_conn
        else:
            addend_in_conn = e.dst_conn
    if acc_in_conn is None or addend_in_conn is None or acc_in_conn == addend_in_conn:
        return None
    # ``acc - x1 - x2`` is order-independent, ``x1 - acc - x2`` is not: the fold refuses the latter.
    update = fold_operator(upd_tasklet, acc_in_conn, addend_in_conn)
    if update is None:
        return None
    out_conn, op_str = update
    identity_value = fold_identity(op_str, sdfg.arrays[acc_name].dtype)
    if identity_value is None:
        return None
    # The mask scalar has the accumulator's type: a narrowing addend would be cut before the update, not after it.
    addend_edge = next(e for e in in_edges if e.dst_conn == addend_in_conn)
    addend_type = sdfg.arrays[addend_edge.data.data].dtype.type
    if not np.can_cast(addend_type, sdfg.arrays[acc_name].dtype.type, "safe"):
        return None
    return MaskedMatch(
        loop=loop,
        cond_block=cb,
        true_branch=true_branch,
        true_state=true_state,
        cond_codeblock=cond_codeblock,
        acc_name=acc_name,
        upd_tasklet=upd_tasklet,
        acc_in_conn=acc_in_conn,
        addend_in_conn=addend_in_conn,
        out_conn=out_conn,
        op_str=op_str,
        identity_value=identity_value,
    )


def guarded_state(
    loop: LoopRegion,
) -> tuple[ConditionalBlock, properties.CodeBlock, ControlFlowRegion, SDFGState] | None:
    """The loop body's one conditional block (beside empty states), its one guarded branch with no else content,
    and that branch's one non-empty state."""
    cond_blocks = []
    for b in loop.nodes():
        if isinstance(b, ConditionalBlock):
            cond_blocks.append(b)
        elif not isinstance(b, SDFGState) or len(b.nodes()) != 0:
            return None
    if len(cond_blocks) != 1:
        return None
    cb = cond_blocks[0]
    non_else = [(c, br) for c, br in cb.branches if c is not None]
    if len(non_else) != 1:
        return None
    if any(branch_has_content(br) for c, br in cb.branches if c is None):
        return None
    cond_codeblock, true_branch = non_else[0]
    if any(not isinstance(n, SDFGState) for n in true_branch.nodes()):
        return None
    content_states = [n for n in true_branch.nodes() if len(n.nodes()) > 0]
    if len(content_states) != 1:
        return None
    return cb, cond_codeblock, true_branch, content_states[0]


def masked_accumulator(true_state: SDFGState, sdfg: SDFG) -> tuple[str, nodes.AccessNode] | None:
    """The one scalar read and written back in ``true_state`` and its sink: the state's only sink, every other
    write going to scratch nothing else sees, as the hoist makes every write unconditional."""
    sources = {
        n.data: n for n in true_state.data_nodes() if true_state.in_degree(n) == 0 and true_state.out_degree(n) > 0
    }
    sinks = {
        n.data: n for n in true_state.data_nodes() if true_state.in_degree(n) > 0 and true_state.out_degree(n) == 0
    }
    acc_candidates = [name for name in sources if name in sinks and scalar_like(sdfg.arrays.get(name))]
    if len(acc_candidates) != 1:
        return None
    acc_name = acc_candidates[0]
    sink_ans = [n for n in true_state.data_nodes() if true_state.in_degree(n) > 0 and true_state.out_degree(n) == 0]
    if len(sink_ans) != 1 or sink_ans[0].data != acc_name:
        return None
    seen_elsewhere = names_seen_outside(true_state, sdfg)
    for n in true_state.data_nodes():
        if (
            n is not sink_ans[0]
            and true_state.in_degree(n) > 0
            and (not sdfg.arrays[n.data].transient or n.data in seen_elsewhere)
        ):
            return None
    return acc_name, sinks[acc_name]


def read_elsewhere(sdfg: SDFG, names: set[str], cond_block: ConditionalBlock) -> bool:
    """Whether any of ``names`` is read outside ``cond_block``'s own conditions: by a state, an interstate edge or
    another region's condition."""
    if not names:
        return False
    if any(names & edge.data.read_symbols() for edge in sdfg.all_interstate_edges(recursive=True)):
        return True
    if any(names & {str(sym) for sym in st.free_symbols} for st in sdfg.states()):
        return True
    return any(
        names & {str(sym) for sym in code.get_free_symbols()}
        for region in sdfg.all_control_flow_regions(recursive=True)
        if region is not cond_block
        for code in region.get_meta_codeblocks()
    )


def hoist_is_trap_free(loop: LoopRegion, state: SDFGState, sdfg: SDFG) -> bool:
    """Whether running ``state`` on every iteration of ``loop`` is safe: the rewrite drops the guard, so a
    computation the guard protected would run where the source never ran it."""
    for node in state.nodes():
        if isinstance(node, nodes.Tasklet):
            if not tasklet_is_trap_free(node, state, sdfg):
                return False
        elif not isinstance(node, nodes.AccessNode):
            return False
    bounds = iterator_bounds(loop)
    if bounds is None:
        return False
    for edge in state.edges():
        if isinstance(edge.src, nodes.AccessNode) and not edge.data.is_empty():
            if not read_in_bounds(edge, state, sdfg, bounds):
                return False
    return True


def tasklet_is_trap_free(tasklet: nodes.Tasklet, state: SDFGState, sdfg: SDFG) -> bool:
    """A Python tasklet with no subscript (an indirection the memlets do not show) and no integer division
    or modulo by anything but a nonzero constant."""
    if tasklet.code.language != dtypes.Language.Python:
        return False
    try:
        tree = ast.parse((tasklet.code.as_string or "").strip())
    except SyntaxError:
        return False
    floating = {
        e.dst_conn
        for e in state.in_edges(tasklet)
        if e.data.data is not None and sdfg.arrays[e.data.data].dtype.type in (np.float16, np.float32, np.float64)
    }
    for expr in ast.walk(tree):
        if isinstance(expr, ast.Subscript):
            return False
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Div, ast.FloorDiv, ast.Mod)):
            if not divisor_is_safe(expr.right, floating):
                return False
        # C's modulo spelled as a call traps on an integer zero like ``%``; the floored helpers return 0 there.
        if (
            isinstance(expr, ast.Call)
            and isinstance(expr.func, ast.Name)
            and expr.func.id in ("CMod", "FtnMod", "c_mod", "ftn_mod")
            and len(expr.args) == 2
            and not divisor_is_safe(expr.args[1], floating)
        ):
            return False
    return True


def divisor_is_safe(divisor: ast.expr, floating: set[str]) -> bool:
    """A nonzero numeric literal, or a floating-point input, whose zero gives an infinity rather than a trap."""
    if isinstance(divisor, ast.Constant):
        return isinstance(divisor.value, (int, float)) and divisor.value != 0
    return isinstance(divisor, ast.Name) and divisor.id in floating


def iterator_bounds(loop: LoopRegion) -> tuple[str, Any, Any] | None:
    """``(iterator name, lowest, highest)`` value of ``loop``'s iterator, or ``None`` when an end or the
    direction is unknown."""
    first = loop_analysis.get_init_assignment(loop)
    last = loop_analysis.get_loop_end(loop)
    stride = loop_analysis.get_loop_stride(loop)
    if first is None or last is None or stride is None:
        return None
    facts = loop.sdfg.facts()
    if loop_analysis._provably_le(1, stride, facts):
        return loop.loop_variable, first, last
    if loop_analysis._provably_le(stride, -1, facts):
        return loop.loop_variable, last, first
    return None


def read_in_bounds(edge: Any, state: SDFGState, sdfg: SDFG, bounds: tuple[str, Any, Any]) -> bool:
    """Whether the read on ``edge`` stays inside its container on every iteration."""
    if edge.data.dynamic:
        return False
    subset = edge.data.get_src_subset(edge, state)
    return subset is not None and subset_in_bounds(subset, sdfg.arrays[edge.src.data], sdfg, bounds)


def subset_in_bounds(subset: Subset, desc: data.Data, sdfg: SDFG, bounds: tuple[str, Any, Any]) -> bool:
    """Whether ``subset`` of ``desc`` stays inside it on every iteration (affine bounds, see :func:`read_in_bounds`)."""
    if len(subset) != len(desc.shape):
        return False
    for (lo, hi, step), extent in zip(subset.ndrange(), desc.shape):
        smallest = affine_extreme(lo, bounds, True, sdfg.facts())
        largest = affine_extreme(hi, bounds, False, sdfg.facts())
        if smallest is None or largest is None:
            return False
        if not (
            loop_analysis._provably_le(0, smallest, sdfg.facts())
            and loop_analysis._provably_le(largest, extent - 1, sdfg.facts())
        ):
            return False
    return True


def affine_extreme(bound: Any, bounds: tuple[str, Any, Any], lowest: bool, facts: symbolic.Facts) -> Any | None:
    """The smallest (``lowest``) or largest value ``bound`` takes over the loop, or ``None`` when ``bound`` is
    not affine in the iterator or the sign of its slope is unknown."""
    name, low, high = bounds
    bound = symbolic.pystr_to_symbolic(str(bound))
    iterator = next((s for s in bound.free_symbols if str(s) == name), None)
    if iterator is None:
        return bound
    slope = symbolic.simplify(bound.diff(iterator), facts)
    if slope.has(iterator):
        return None
    if loop_analysis._provably_le(0, slope, facts):
        rising = True
    elif loop_analysis._provably_le(slope, 0, facts):
        rising = False
    else:
        return None
    return bound.subs(iterator, low if rising == lowest else high)


def branch_has_content(branch: ControlFlowBlock) -> bool:
    """Whether a conditional branch holds anything but label-scaffolding: a non-empty state, or a non-state block."""
    if not isinstance(branch, ControlFlowRegion):
        return False
    for n in branch.nodes():
        if isinstance(n, SDFGState) and len(n.nodes()) > 0:
            return True
        if not isinstance(n, SDFGState):
            return True
    return False


def find_update_tasklet(state: SDFGState, sink_an: nodes.AccessNode) -> nodes.Tasklet | None:
    """The tasklet writing ``sink_an``, through access nodes and identity tasklets."""
    cur = sink_an
    while True:
        ins = list(state.in_edges(cur))
        if len(ins) != 1:
            return None
        upstream = ins[0].src
        if isinstance(upstream, nodes.AccessNode):
            cur = upstream
            continue
        if not isinstance(upstream, nodes.Tasklet):
            return None
        # Is this an identity passthrough? Walk further back.
        try:
            tree = ast.parse((upstream.code.as_string or "").strip())
        except SyntaxError:
            return upstream  # treat as the update; downstream will refuse
        if len(tree.body) == 1 and isinstance(tree.body[0], ast.Assign) and isinstance(tree.body[0].value, ast.Name):
            # Identity tasklet -> step over.
            t_ins = list(state.in_edges(upstream))
            if len(t_ins) != 1:
                return None
            cur = t_ins[0].src
            if not isinstance(cur, nodes.AccessNode):
                return None
            continue
        return upstream


def trace_back_to_source(state: SDFGState, start: nodes.Node) -> nodes.AccessNode | None:
    """The source access node ``start`` reads through a chain of access nodes, or ``None``."""
    cur = start
    while True:
        if not isinstance(cur, nodes.AccessNode):
            return None
        if state.in_degree(cur) == 0:
            return cur
        ins = list(state.in_edges(cur))
        if len(ins) != 1:
            return None
        cur = ins[0].src


def addend_gather(match: MaskedMatch) -> tuple[str, Subset | None] | None:
    """``(array, subset)`` of the addend read, through one transient hop or directly, or ``None``."""
    addend_edge = next(
        (e for e in match.true_state.in_edges(match.upd_tasklet) if e.dst_conn == match.addend_in_conn), None
    )
    if addend_edge is None or not isinstance(addend_edge.src, nodes.AccessNode):
        return None
    src = addend_edge.src
    if match.true_state.in_degree(src) == 1:
        pred = match.true_state.in_edges(src)[0]
        if isinstance(pred.src, nodes.AccessNode) and pred.data is not None:
            return pred.src.data, pred.data.get_src_subset(pred, match.true_state)
    return src.data, addend_edge.data.subset


def rewrite_masked(match: MaskedMatch, sdfg: SDFG) -> bool:
    """Splice ``masked = __addend if cond else IDENTITY`` before the update and hoist the branch state, its addend
    producer with it."""
    loop = match.loop
    true_state = match.true_state
    # The guard's addend read becomes ``__addend``, every other array read a wired ``__guardN`` input.
    guard_inputs: dict[str, tuple[str, str]] = {}
    cond_expr = resolve_guard_cond(match, sdfg, guard_inputs)
    if cond_expr is None:
        return False

    acc_desc = sdfg.arrays[match.acc_name]
    masked_val, masked_desc = sdfg.add_scalar(
        f"{match.acc_name}_masked_val", acc_desc.dtype, transient=True, find_new_name=True
    )
    mask_body_text = mask_body(cond_expr, match.identity_value)
    # dict.fromkeys keeps the guard connectors in AST order; a set would reorder them per process.
    mask_tasklet = true_state.add_tasklet(
        name=f"{match.acc_name}_mask",
        inputs=dict.fromkeys(["__addend", *guard_inputs]),
        outputs=dict.fromkeys(["__out"]),
        code=mask_body_text,
        language=dtypes.Language.Python,
    )

    # ``producer -> update`` becomes ``producer -> mask -> masked_val -> update``.
    addend_edge = next(e for e in true_state.in_edges(match.upd_tasklet) if e.dst_conn == match.addend_in_conn)
    acc_subset = "0"
    masked_an = true_state.add_access(masked_val)
    true_state.add_edge(
        addend_edge.src, addend_edge.src_conn, mask_tasklet, "__addend", copy.deepcopy(addend_edge.data)
    )
    true_state.remove_edge(addend_edge)
    true_state.add_edge(mask_tasklet, "__out", masked_an, None, Memlet(data=masked_val, subset=acc_subset))
    true_state.add_edge(
        masked_an, None, match.upd_tasklet, match.addend_in_conn, Memlet(data=masked_val, subset=acc_subset)
    )

    # The guard's own array reads, as mask inputs.
    for conn, (arr_name, idx_str) in guard_inputs.items():
        true_state.add_edge(
            true_state.add_read(arr_name), None, mask_tasklet, conn, Memlet(data=arr_name, subset=idx_str)
        )

    # Hoist the true-branch state into the loop in the ConditionalBlock's place, stripping dead iedge assignments
    # (the resolved cond no longer references the gather symbols).
    was_start = match.cond_block is loop.start_block
    match.true_branch.remove_node(true_state)
    loop.add_node(true_state, is_start_block=was_start, ensure_unique_name=True)
    for ie in list(loop.in_edges(match.cond_block)):
        stripped = InterstateEdge(condition=ie.data.condition, assignments={})
        loop.add_edge(ie.src, true_state, stripped)
        loop.remove_edge(ie)
    for oe in list(loop.out_edges(match.cond_block)):
        loop.add_edge(true_state, oe.dst, oe.data)
        loop.remove_edge(oe)

    # Drop the now-disconnected ConditionalBlock and collapse empty wrapper states.
    loop.remove_node(match.cond_block)
    collapse_empty_wrappers(loop)
    return True


def mask_body(cond_expr: str, identity_value: object) -> str:
    """Python source for the elementwise mask tasklet ``__out = (__addend if (cond) else IDENTITY)``, built as an
    AST so the resolved cond sub-expression is spliced structurally (no string surgery)."""
    cond_ast = ast.parse(cond_expr, mode="eval").body
    masked = ast.IfExp(
        test=cond_ast, body=ast.Name(id="__addend", ctx=ast.Load()), orelse=ast.Constant(value=identity_value)
    )
    assign = ast.Assign(targets=[ast.Name(id="__out", ctx=ast.Store())], value=masked)
    module = ast.Module(body=[assign], type_ignores=[])
    ast.fix_missing_locations(module)
    return ast.unparse(module)


def resolve_guard_cond(match: MaskedMatch, sdfg: SDFG, guard_inputs: dict[str, tuple[str, str]]) -> str | None:
    """Rewrite the cond expression over tasklet input connectors only."""
    cond_text = match.cond_codeblock.as_string.strip()

    # The interstate bindings, parsed once.
    binding_asts: dict[str, ast.AST] = {}
    for e in match.loop.all_interstate_edges():
        for lhs, rhs in (e.data.assignments or {}).items():
            try:
                binding_asts[lhs] = ast.parse(str(rhs), mode="eval").body
            except SyntaxError:
                continue

    # A guard read of the addend's own element (``a[i] > K``) resolves to ``__addend``.
    connector_for_access: dict[tuple, str] = {}
    gather = addend_gather(match)
    if gather is not None:
        arr_name, sub = gather
        if sub is not None:
            try:
                key = tuple(str(lo) for lo, hi, step in as_range(sub).ranges)
                connector_for_access[(arr_name, key)] = "__addend"
            except Exception:
                pass

    # A read that is neither the addend nor a wireable ``__guardN`` input lands in ``unwireable``: a refusal.
    unwireable: list[ast.AST] = []
    resolving: dict[str, None] = {}

    class GuardSubst(ast.NodeTransformer):
        """Inline interstate bindings, remap the addend's element, and wire other guard reads as mask inputs."""

        def visit_Name(self, node: ast.Name) -> ast.AST:
            # An interstate-bound gather symbol inlines (``a_index`` -> ``a[i]``), its subscripts visited too.
            if node.id in binding_asts:
                if node.id in resolving:
                    unwireable.append(node)
                    return node
                resolving[node.id] = None
                try:
                    # A fresh copy per use: shared nodes break ``fix_missing_locations``.
                    sub = ast.copy_location(copy.deepcopy(binding_asts[node.id]), node)
                    return self.visit(sub)
                finally:
                    del resolving[node.id]
            # A container read by name (a scalar guard, the running sum itself) would reach the mask unwired.
            if node.id in sdfg.arrays:
                unwireable.append(node)
            return node

        def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
            node.slice = self.visit(node.slice)  # the subscripted name itself is no bare read
            if not isinstance(node.value, ast.Name):
                unwireable.append(node)  # subscript of a non-name (e.g. a call result)
                return node
            arr_name = node.value.id
            idx = node.slice
            try:
                idx_str = ast.unparse(idx)
            except Exception:
                unwireable.append(node)
                return node
            key = (arr_name, (idx_str,))
            conn = connector_for_access.get(key)
            if conn is None:
                # Not the addend's element: wire this read as its own mask input.
                if not guard_read_is_wireable(match, sdfg, arr_name, idx):
                    unwireable.append(node)
                    return node
                conn = f"__guard{len(guard_inputs)}"
                guard_inputs[conn] = (arr_name, idx_str)
                connector_for_access[key] = conn  # reuse one connector per distinct element
            return ast.copy_location(ast.Name(id=conn, ctx=ast.Load()), node)

    try:
        cond_ast = ast.parse(cond_text, mode="eval").body
    except SyntaxError:
        return cond_text
    new_ast = GuardSubst().visit(cond_ast)
    if unwireable:
        return None
    ast.fix_missing_locations(new_ast)
    try:
        return ast.unparse(new_ast)
    except Exception:
        return cond_text


def guard_read_is_wireable(match: MaskedMatch, sdfg: SDFG, arr_name: str, idx: ast.AST) -> bool:
    """Can ``arr_name[idx]`` be handed to the mask tasklet as a plain input edge?"""
    desc = sdfg.arrays.get(arr_name)
    if desc is None:
        return False
    available = available_symbols(match, sdfg)
    for sub in ast.walk(idx):
        if isinstance(sub, (ast.Subscript, ast.Call)):
            return False  # data-dependent (indirect) index -- not a static memlet subset
        if isinstance(sub, ast.Name) and sub.id not in available:
            return False  # not a symbol we can put in a subset
    written = (n.data for n in match.true_state.data_nodes() if match.true_state.in_degree(n) > 0)
    if arr_name in written:
        return False
    # The mask reads it on every iteration, where the source's ``and`` / ``if`` may have skipped it.
    bounds = iterator_bounds(match.loop)
    try:
        dims = idx.elts if isinstance(idx, ast.Tuple) else [idx]
        subset = subsets.Range.from_string(", ".join(ast.unparse(d) for d in dims))
    except (SyntaxError, TypeError, ValueError):
        return False
    # A symbol one interstate edge assigns takes that value at the guard (``off = 1`` on the edge into the loop).
    assigned: dict[str, list[str]] = {}
    for edge in sdfg.all_interstate_edges(recursive=True):
        for lhs, rhs in edge.data.assignments.items():
            assigned.setdefault(lhs, []).append(rhs)
    values = {
        symbolic.symbol(lhs): symbolic.pystr_to_symbolic(rhs[0]) for lhs, rhs in assigned.items() if len(rhs) == 1
    }
    if values:
        subset.replace(values)
    return bounds is not None and subset_in_bounds(subset, desc, sdfg, bounds)


def available_symbols(match: MaskedMatch, sdfg: SDFG) -> dict[str, None]:
    """Names usable in a memlet subset at the update tasklet, from the DEFINED-symbol API rather than
    ``sdfg.symbols`` membership."""
    return dict.fromkeys(
        [*match.true_state.symbols_defined_at(match.upd_tasklet), *match.true_state.defined_symbols(), *sdfg.constants]
    )


def collapse_empty_wrappers(loop: LoopRegion) -> None:
    """Eliminate empty states in the loop body whose only role is to host an iedge, after the rewrite stripped the
    dead iedge assignments: the wrapper is structurally empty and its outgoing iedge carries nothing."""
    changed = True
    while changed:
        changed = False
        for blk in list(loop.nodes()):
            if not isinstance(blk, SDFGState) or len(blk.nodes()) > 0:
                continue
            in_es = list(loop.in_edges(blk))
            out_es = list(loop.out_edges(blk))
            # Only collapse states with a single successor + no iedge assignments on the outgoing edge.
            if len(out_es) != 1:
                continue
            oe = out_es[0]
            if oe.data.assignments:
                continue
            # The entry is spliced out only when its successor becomes the new source.
            if blk is loop.start_block and (in_es or loop.in_degree(oe.dst) != 1):
                continue
            for ie in in_es:
                loop.add_edge(ie.src, oe.dst, ie.data)
                loop.remove_edge(ie)
            loop.remove_edge(oe)
            loop.remove_node(blk)
            changed = True
            break


def folds_acc(update: sympy.Basic) -> bool:
    """Whether ``update`` folds the previous value with an associative, commutative operator."""
    if reduction_fold(update, ACC_PREV) is not None:
        return True
    # ``^`` reduces but is no fold head of ``REDUCE_WCR``.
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
    the index half against its sibling. An opaque guard never orders, so it is never an argmax.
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
    (a fold under it is masked, never plain) but which no condition-text parser sees. A conjunction
    holding it is opaque too.
    """
    if guard is None:
        return False
    if isinstance(guard, sympy.Symbol):
        return str(guard) == "guard"
    return isinstance(guard, sympy.And) and any(guard_is_opaque(part) for part in guard.args)


def sibling_containers(carried: Carried) -> set[str]:
    """The containers ``carried``'s loop carries besides ``carried`` itself (the argmax index rides one)."""
    # Reads only.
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

    A value the body never reads is a reduction; every row here needs the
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

    Assignments on the loop's interstate edges only. The closure is transitive (``trans_index`` reads ``state_index``,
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
            continue  # An inner loop carries its own values.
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
    return symbolic.conjunction(first, second)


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
    staging transient.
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


def find_adjacent_access(loop: LoopRegion, container: str, before: bool) -> MultiConnectorEdge[Memlet] | None:
    """The write before (or read after) ``container`` in an adjacent parent state of ``loop``."""
    parent = loop.parent_graph
    if parent is None:
        return None
    for edge in parent.in_edges(loop) if before else parent.out_edges(loop):
        adj = edge.src if before else edge.dst
        if isinstance(adj, SDFGState):
            for data_edge in adj.edges():
                endpoint = data_edge.dst if before else data_edge.src
                if (
                    isinstance(endpoint, nodes.AccessNode)
                    and endpoint.data == container
                    and not data_edge.data.is_empty()
                ):
                    return data_edge
    return None


def find_seed(loop: LoopRegion, container: str) -> MultiConnectorEdge[Memlet] | None:
    """The write of ``container`` in the state before ``loop``, if its parent has one."""
    return find_adjacent_access(loop, container, before=True)


def find_combine(loop: LoopRegion, container: str) -> MultiConnectorEdge[Memlet] | None:
    """The read of ``container`` in the state after ``loop``, if its parent has one."""
    return find_adjacent_access(loop, container, before=False)


#: AST binop type -> operator source string. Only associative+commutative ops.
FOLDABLE_OPS: dict[type[ast.operator], str] = {ast.Add: "+", ast.Mult: "*"}


def binop_op(tasklet: nodes.Tasklet) -> type[ast.operator] | None:
    """The AST binop type if ``tasklet`` is a single ``__out = a OP b`` with a foldable ``OP``; else ``None``."""
    stmt = tasklet_assignment(tasklet)
    if stmt is None:
        return None
    rhs = stmt.value
    if isinstance(rhs, ast.BinOp) and type(rhs.op) in FOLDABLE_OPS:
        return type(rhs.op)
    return None


def chase_write_to_accum(
    state: SDFGState, sdfg: SDFG, out_edge: MultiConnectorEdge[Memlet]
) -> tuple[nodes.AccessNode, list[nodes.AccessNode], list[nodes.Tasklet]] | None:
    """From a binop's output edge, follow the staging chain forward to the AccessNode it ultimately writes."""
    intermediates: list[nodes.AccessNode] = []
    copies: list[nodes.Tasklet] = []
    if out_edge.data.wcr is not None:
        return None
    node: nodes.Node = out_edge.dst
    while True:
        if not isinstance(node, nodes.AccessNode):
            return None
        desc = sdfg.arrays.get(node.data)
        if desc is None:
            return None
        # A non-transient (or multiply-connected) AccessNode is the final target.
        if not desc.transient:
            return node, intermediates, copies
        outs = state.out_edges(node)
        # Terminal transient accumulator (e.g. a transient scalar written back by
        # the loop): no further consumer inside the state.
        if len(outs) != 1 or len(state.in_edges(node)) != 1:
            return node, intermediates, copies
        nxt = outs[0]
        if nxt.data.wcr is not None:
            return None
        if isinstance(nxt.dst, nodes.AccessNode):
            # Direct transient->AccessNode memlet copy (post-TrivialTaskletElimination shape).
            intermediates.append(node)
            node = nxt.dst
            continue
        if not isinstance(nxt.dst, nodes.Tasklet):
            return node, intermediates, copies
        copy_conn = copy_input_connector(nxt.dst)
        if copy_conn is None or nxt.dst_conn != copy_conn:
            return node, intermediates, copies
        copy_tasklet = nxt.dst
        cout = state.out_edges(copy_tasklet)
        if len(cout) != 1 or cout[0].data.wcr is not None:
            return None
        intermediates.append(node)
        copies.append(copy_tasklet)
        node = cout[0].dst


@dataclass(eq=False, slots=True)
class ChainStep:
    """One ``acc[S] = acc[S] OP inc`` accumulation in the chain."""

    binop: nodes.Tasklet
    acc_read_node: nodes.AccessNode  # AccessNode(acc) feeding the accumulator connector
    acc_read_edge: MultiConnectorEdge[Memlet]  # acc_read_node -> binop (accumulator operand)
    inc_edge: MultiConnectorEdge[Memlet]  # <src> -> binop (increment operand)
    write_final: nodes.AccessNode  # AccessNode(acc) this step ultimately writes
    write_intermediates: list[nodes.AccessNode]  # transient staging nodes to delete
    write_copies: list[nodes.Tasklet]  # copy tasklets to delete
    acc_name: str
    write_subset: str
    op_type: type[ast.operator]


def same_reduction(step: ChainStep, other: ChainStep) -> bool:
    """Whether ``step`` updates ``other``'s accumulator slot with the same foldable operator."""
    return step.acc_name == other.acc_name and step.write_subset == other.write_subset and step.op_type is other.op_type


def chain_head(step: ChainStep, steps_by_write: dict[nodes.AccessNode, ChainStep], bound: int) -> ChainStep:
    """The first step of ``step``'s chain: walk back while another step of the same reduction wrote its read."""
    head = step
    for hop in range(bound):
        prev = steps_by_write.get(head.acc_read_node)
        if prev is None or not same_reduction(prev, head):
            break
        head = prev
    return head


def fuse_chained_increments(sdfg: SDFG) -> int:
    """Re-associate every chain of same-accumulator ``+``/``*`` updates into one; how many chains folded."""
    folded = 0
    for entry in index_loops(sdfg):
        loop = entry.loop
        if loop.pinned_sequential or not loop.loop_variable:
            continue
        for st in loop.states():
            folded += fuse_chained_state(entry.owner, st)
    return folded


def fuse_chained_state(sdfg: SDFG, st: SDFGState) -> int:
    """Fold the chained same-accumulator updates of ``st``; how many chains folded."""
    chains = collect_chains(sdfg, st)
    for op_type, steps in chains:
        apply_fusion(sdfg, st, op_type, steps)
    return len(chains)


def collect_chains(sdfg: SDFG, st: SDFGState) -> list[tuple[type[ast.operator], list[ChainStep]]]:
    """Every foldable same-accumulator chain of ``st`` with its operator: a clean linear chain of two steps or more."""
    steps_by_read: dict[nodes.AccessNode, ChainStep] = {}
    steps_by_write: dict[nodes.AccessNode, ChainStep] = {}
    all_steps: list[ChainStep] = []
    for tasklet in [n for n in st.nodes() if isinstance(n, nodes.Tasklet)]:
        step = accumulation_step(sdfg, st, tasklet)
        if step is None:
            continue
        all_steps.append(step)
        steps_by_read.setdefault(step.acc_read_node, step)
        steps_by_write.setdefault(step.write_final, step)

    # Group steps that share the same accumulator/slot/op and form a linear chain.
    chains: list[tuple[type[ast.operator], list[ChainStep]]] = []
    used: dict[ChainStep, None] = {}
    bound = len(all_steps) + 1
    for step in all_steps:
        if step in used:
            continue
        chain = chain_through(chain_head(step, steps_by_write, bound), steps_by_read, used, bound)
        # A clean linear chain: nothing else touches acc[slot] out of chain order.
        if len(chain) >= 2 and chain_is_clean(st, chain):
            chains.append((step.op_type, chain))
    return chains


def accumulation_step(sdfg: SDFG, st: SDFGState, tasklet: nodes.Tasklet) -> ChainStep | None:
    """The ``acc[slot] = acc[slot] OP inc`` record of ``tasklet``, or ``None`` if it is not that shape."""
    op_type = binop_op(tasklet)
    if op_type is None:
        return None
    in_edges = value_edges(st.in_edges(tasklet))
    out_edges = value_edges(st.out_edges(tasklet))
    if len(in_edges) != 2 or len(out_edges) != 1:
        return None
    chased = chase_write_to_accum(st, sdfg, out_edges[0])
    if chased is None:
        return None
    write_final, intermediates, copies = chased
    acc_name = write_final.data
    # The edge into write_final carries the written slot.
    wfin = st.in_edges(write_final)
    if len(wfin) != 1:
        return None
    write_subset = str(wfin[0].data.subset)
    acc_edges = [
        e
        for e in in_edges
        if isinstance(e.src, nodes.AccessNode) and e.src.data == acc_name and str(e.data.subset) == write_subset
    ]
    if len(acc_edges) != 1:
        return None
    acc_edge = acc_edges[0]
    inc_edges = [e for e in in_edges if e is not acc_edge]
    if len(inc_edges) != 1:
        return None
    inc_edge = inc_edges[0]
    # An increment reading the accumulator is a recurrence.
    if isinstance(inc_edge.src, nodes.AccessNode) and inc_edge.src.data == acc_name:
        return None
    # ``acc OP inc`` on the connectors themselves: the fold rewires the raw input, so ``acc + 3.0 * v`` would lose
    # its ``3.0 *``.
    update = AugAssignToWCR.name_increment(tasklet, out_edges[0].src_conn, acc_edge.dst_conn)
    if update is None or update[0] != FOLDABLE_OPS[op_type] or update[1].id != inc_edge.dst_conn:
        return None
    if sdfg.arrays.get(acc_name) is None:
        return None
    return ChainStep(
        tasklet, acc_edge.src, acc_edge, inc_edge, write_final, intermediates, copies, acc_name, write_subset, op_type
    )


def chain_through(
    head: ChainStep, steps_by_read: dict[nodes.AccessNode, ChainStep], used: dict[ChainStep, None], bound: int
) -> list[ChainStep]:
    """The steps from ``head`` on, each reading what the previous wrote, on one accumulator slot and op."""
    chain: list[ChainStep] = []
    cur: ChainStep | None = head
    while cur is not None and len(chain) < bound:
        if not same_reduction(cur, head) or cur in used:
            break
        chain.append(cur)
        used[cur] = None
        cur = steps_by_read.get(cur.write_final)
    return chain


def chain_is_clean(st: SDFGState, chain: list[ChainStep]) -> bool:
    """Whether the fold may delete the chain: no ordering edge on a deleted node, single-edged intermediates."""
    # remove_node would take a deleted chain node's ordering memlets with it.
    for step in chain[1:]:
        for node in (step.binop, *step.write_copies, *step.write_intermediates):
            if any(e.data is not None and e.data.is_empty() for e in (*st.in_edges(node), *st.out_edges(node))):
                return False
    # Every intermediate accumulator node (written by step k, read by step k+1) must
    # have exactly one out edge (into step k+1's binop) and one in edge.
    for k in range(len(chain) - 1):
        mid = chain[k].write_final
        if mid is not chain[k + 1].acc_read_node:
            return False
        if len(st.out_edges(mid)) != 1 or len(st.in_edges(mid)) != 1:
            return False
    return True


def apply_fusion(sdfg: SDFG, st: SDFGState, op_type: type[ast.operator], chain: list[ChainStep]) -> None:
    """Fold ``chain`` into its first step: one combined increment, one write to the terminal node, the rest deleted."""
    op_str = FOLDABLE_OPS[op_type]
    first = chain[0]
    last = chain[-1]
    acc_name = first.acc_name

    # 1. Build a combined-increment operator tree over the per-step increment sources.
    dtype = sdfg.arrays[acc_name].dtype
    inc_edges = [s.inc_edge for s in chain]

    def fresh_scalar(name_hint: str) -> str:
        """A new transient scalar of the accumulator dtype, named after ``name_hint``."""
        return sdfg.add_scalar(name_hint, dtype, transient=True, find_new_name=True)[0]

    # Detach the increment edges from their binops; we re-source them into the fold tree.
    for e in inc_edges:
        st.remove_edge(e)

    # Fold: acc_inc = inc_0 OP inc_1 OP ... via (len-1) binop tasklets.
    cur_scalar_node: nodes.AccessNode | None = None  # AccessNode holding the running fold
    for idx in range(1, len(inc_edges)):
        left_edge = inc_edges[idx - 1] if cur_scalar_node is None else None
        right_edge = inc_edges[idx]
        # Ordered dicts, not set literals: ``add_tasklet`` turns a set into the connector dict, so the set's hash
        # order becomes the in_connectors order and codegen emits the connector declarations in that order --
        # byte-different C for the same input on every run.
        fold_t = st.add_tasklet(
            f"_fuse_red_{idx}",
            dict.fromkeys(["__in1", "__in2"]),
            dict.fromkeys(["__out"]),
            # In the accumulator type: narrower increments widen before they combine, as each step did.
            f"__out = (dace.{dtype.to_string()}(__in1) {op_str} dace.{dtype.to_string()}(__in2))",
        )
        if cur_scalar_node is None:
            st.add_edge(
                required(left_edge).src,
                required(left_edge).src_conn,
                fold_t,
                "__in1",
                copy.deepcopy(required(left_edge).data),
            )
        else:
            run = cur_scalar_node.data
            st.add_edge(cur_scalar_node, None, fold_t, "__in1", Memlet.from_array(run, sdfg.arrays[run]))
        st.add_edge(right_edge.src, right_edge.src_conn, fold_t, "__in2", copy.deepcopy(right_edge.data))
        fold_name = fresh_scalar("_fused_inc")
        fold_node = st.add_access(fold_name)
        st.add_edge(fold_t, "__out", fold_node, None, Memlet.from_array(fold_name, sdfg.arrays[fold_name]))
        cur_scalar_node = fold_node

    # 2. Re-plug the first step's binop increment operand to the folded increment.
    inc_conn = first.inc_edge.dst_conn
    st.add_edge(
        cur_scalar_node,
        None,
        first.binop,
        inc_conn,
        Memlet.from_array(required(cur_scalar_node).data, sdfg.arrays[required(cur_scalar_node).data]),
    )

    # 3. Redirect the first step's write path to the terminal accumulator node.
    first_write = first.write_final
    term = last.write_final
    if first_write is not term:
        in_e = st.in_edges(first_write)[0]  # copy_tasklet -> first_write
        new_data = copy.deepcopy(in_e.data)
        new_data.data = term.data
        st.add_edge(in_e.src, in_e.src_conn, term, in_e.dst_conn, new_data)
        st.remove_edge(in_e)

    # 4. Delete every downstream chain node (steps 1..k-1): their binop, staging copy tasklets + transients, and the
    # intermediate accumulator nodes each step wrote (which the next step read).
    to_remove: dict[nodes.Node, None] = {}
    for s in chain[1:]:
        to_remove[s.binop] = None
        to_remove.update(dict.fromkeys(s.write_copies))
        to_remove.update(dict.fromkeys(s.write_intermediates))
    # Intermediate accumulator nodes: every step's write target except the terminal.
    for s in chain[:-1]:
        to_remove[s.write_final] = None
    to_remove.pop(term, None)
    to_remove.pop(chain[0].acc_read_node, None)
    for n in list(to_remove):
        if n in st.nodes():
            st.remove_node(n)
    # Any transient AccessNode left dangling by the increment detach.
    for n in list(st.nodes()):
        if isinstance(n, nodes.AccessNode) and st.degree(n) == 0:
            desc = sdfg.arrays.get(n.data)
            if desc is not None and desc.transient:
                st.remove_node(n)


#: The tasklet spelling of each operator a combine may use.
CALLS = {dtypes.ReductionType.Max: "max", dtypes.ReductionType.Min: "min"}
OPERATORS = {dtypes.ReductionType.Sum: ast.Add, dtypes.ReductionType.Product: ast.Mult}


def combines(tasklet: nodes.Tasklet, operator: dtypes.ReductionType) -> bool:
    """Whether ``tasklet`` is ``out = op(a, b)`` over its two input connectors."""
    value = assigned_value(tasklet)
    if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == CALLS.get(operator):
        operands = value.args
    elif isinstance(value, ast.BinOp) and OPERATORS.get(operator) is type(value.op):
        operands = [value.left, value.right]
    else:
        return False
    names = {o.id for o in operands if isinstance(o, ast.Name)}
    return len(operands) == 2 and len(names) == 2 and names == set(tasklet.in_connectors)


def fold_combine(sdfg: SDFG, state: SDFGState, reduce: Reduce) -> bool:
    """Fold the combine after ``reduce`` into it; whether it did."""
    outs = state.out_edges(reduce)
    if len(outs) != 1 or not isinstance(outs[0].dst, nodes.AccessNode) or outs[0].data.wcr is not None:
        return False
    result = outs[0].dst
    desc = sdfg.arrays[result.data]
    operator = detect_reduction_type(reduce.wcr)
    if not desc.transient or desc.total_size != 1 or state.in_degree(result) != 1 or state.out_degree(result) != 1:
        return False
    identity = dtypes.reduction_identity(desc.dtype, operator)
    if identity is None or reduce.identity is None or float(reduce.identity) != float(identity):
        return False
    combine = state.out_edges(result)[0].dst
    if not isinstance(combine, nodes.Tasklet) or not combines(combine, operator) or state.out_degree(combine) != 1:
        return False
    read = next(e for e in state.in_edges(combine) if e.src is not result)
    write = state.out_edges(combine)[0]
    if not isinstance(read.src, nodes.AccessNode) or not isinstance(write.dst, nodes.AccessNode):
        return False
    target = write.dst.data
    element = write.data.get_dst_subset(write, state)
    if read.src.data != target or sdfg.arrays[target].dtype != desc.dtype or element.num_elements() != 1:
        return False
    if str(read.data.get_src_subset(read, state)) != str(element) or state.in_degree(write.dst) != 1:
        return False
    if any(n.data == target and n not in (read.src, write.dst) for n in state.data_nodes()):
        return False
    if any(s is not state and n.data == result.data for s in sdfg.states() for n in s.data_nodes()):
        return False
    # A combine its enclosing loop carries is a row's update, not a post-loop fold (the array row's
    # ``X[s] = X[s] + r`` inside its loop): the row rewrites own it, folding here would steal their input.
    for loop in enclosing_loops(state):
        if any(carried.container == target for carried in carried_values(loop)):
            return False

    state.add_edge(reduce, outs[0].src_conn, write.dst, None, Memlet(data=target, subset=copy.deepcopy(element)))
    state.remove_nodes_from([result, combine])
    if state.degree(read.src) == 0:
        state.remove_node(read.src)
    else:  # whatever the state did to the element before, the fold starts from
        state.add_nedge(read.src, reduce, Memlet())
    reduce.identity = None
    sdfg.remove_data(result.data, validate=False)
    return True


def fold_combines(sdfg: SDFG) -> int:
    """Fold every combine in ``sdfg`` into its reduction; how many folded."""
    folded = 0
    for sd in sdfg.all_sdfgs_recursive():
        for state in sd.states():
            for reduce in [n for n in state.nodes() if isinstance(n, Reduce)]:
                folded += fold_combine(sd, state, reduce)
    return folded


def seed_constant(tasklet: nodes.Tasklet) -> float | None:
    """The number a ``o = <constant>`` Python tasklet stores, or ``None``."""
    assign = tasklet_assignment(tasklet)
    if assign is None:
        return None
    try:
        value = ast.literal_eval(assign.value)
    except ValueError:
        return None
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def fold_seed(sdfg: SDFG, state: SDFGState, reduce: Reduce) -> bool:
    """Drop the identity seed of ``reduce`` and give the reduction that identity; whether it did."""
    outs = state.out_edges(reduce)
    if len(outs) != 1 or not isinstance(outs[0].dst, nodes.AccessNode) or outs[0].data.wcr is not None:
        return False
    target = outs[0].dst
    identity = dtypes.reduction_identity(sdfg.arrays[target.data].dtype, detect_reduction_type(reduce.wcr))
    if identity is None:
        return False
    written = outs[0].data.get_dst_subset(outs[0], state)
    scope = state.scope_dict()
    for seed in state.data_nodes():
        if seed is target or seed.data != target.data or state.in_degree(seed) != 1:
            continue
        edge = state.in_edges(seed)[0]
        tasklet = edge.src
        if not isinstance(tasklet, nodes.Tasklet) or state.in_degree(tasklet) != 0 or state.out_degree(tasklet) != 1:
            continue
        if scope[tasklet] is not scope[reduce] or str(edge.data.get_dst_subset(edge, state)) != str(written):
            continue
        value = seed_constant(tasklet)
        if value is None or value != float(identity):
            continue
        # The seed only orders the reduction: no data edge reads it
        if any(not e.data.is_empty() for e in state.out_edges(seed)):
            continue
        reduce.identity = identity
        state.remove_node(seed)
        state.remove_node(tasklet)
        return True
    return False


def bounds_are_concrete(loop: LoopRegion) -> bool:
    """Whether the trip count of ``loop`` is a compile-time integer: a symbolic extent is refused on cost, since
    whether running the accumulations in parallel, as WCR updates, beats the sequential loop depends on the inner
    map's size, and without a number for it the pass cannot decide."""
    bounds = loop_analysis.loop_range(loop)
    return bounds is not None and all(not symbolic.pystr_to_symbolic(bound).free_symbols for bound in bounds)


def carried_update(loop: LoopRegion) -> tuple[SDFGState, AugAssignToWCR] | None:
    """The first update in a map of ``loop``, over a concrete range, of an element no iteration of ``loop`` moves, whose
    accumulator nothing else reads: the read-back it drops is what a recurrence needs."""
    itervar = loop.loop_variable
    for state in loop.states():
        for tasklet in [n for n in state.nodes() if isinstance(n, nodes.Tasklet)]:
            entry = state.entry_node(tasklet)
            # A symbolic range is refused on cost, as a symbolic trip count is (see ``bounds_are_concrete``)
            if not isinstance(entry, nodes.MapEntry) or entry.map.range.free_symbols:
                continue
            for expr, binding in map_tasklet_augassign_candidates(state, entry, tasklet):
                source, target = binding[AugAssignToWCR.input], binding[AugAssignToWCR.output]
                written = state.edges_between(binding[AugAssignToWCR.map_exit], target)
                if source.data != target.data or any(
                    e.data.wcr is not None or itervar in {str(s) for s in e.data.subset.free_symbols} for e in written
                ):
                    continue
                xform = AugAssignToWCR()
                xform.setup_match(state.sdfg, state.parent_graph.cfg_id, state.block_id, binding, expr, override=True)
                if xform.can_be_applied(state, expr, state.sdfg, permissive=True) and only_read_modify_written(
                    loop, target.data
                ):
                    return state, xform
    return None


def fold_identity_seeds(sdfg: SDFG) -> int:
    """Fold every identity seed in ``sdfg`` into its reduction; how many folded."""
    folded = 0
    for sd in sdfg.all_sdfgs_recursive():
        for state in sd.states():
            for reduce in [n for n in state.nodes() if isinstance(n, Reduce) and n.identity is None]:
                folded += fold_seed(sd, state, reduce)
    return folded


def updated_containers(loop: LoopRegion) -> set[str]:
    """Containers a tasklet in ``loop`` both reads and writes: the candidates for an in-place update."""
    names: set[str] = set()
    for state in loop.states():
        for tasklet in [n for n in state.nodes() if isinstance(n, nodes.Tasklet)]:
            reads = {e.data.data for e in state.in_edges(tasklet) if not e.data.is_empty()}
            names |= reads & {e.data.data for e in state.out_edges(tasklet) if not e.data.is_empty()}
    return names


def updates_of(state: SDFGState, name: str) -> list[tuple[nodes.Tasklet, AugAssignToWCR | None]]:
    """Each tasklet in ``state`` reading and writing ``name``, with its WCR-matching update or ``None``."""
    found: list[tuple[nodes.Tasklet, AugAssignToWCR | None]] = []
    for tasklet in [n for n in state.nodes() if isinstance(n, nodes.Tasklet)]:
        ins = [e for e in state.in_edges(tasklet) if not e.data.is_empty() and e.data.data == name]
        outs = [e for e in state.out_edges(tasklet) if not e.data.is_empty() and e.data.data == name]
        if not ins or not outs:
            continue
        found.append((tasklet, update_match(state, tasklet, ins, outs)))
    return found


def update_match(
    state: SDFGState,
    tasklet: nodes.Tasklet,
    ins: list[MultiConnectorEdge[Memlet]],
    outs: list[MultiConnectorEdge[Memlet]],
) -> AugAssignToWCR | None:
    """The update of a free tasklet (``f[j] = f[j] - d`` inside a pair loop) or one in a top-level map."""
    entry = state.entry_node(tasklet)
    if entry is not None and state.entry_node(entry) is not None:
        return None
    if len(ins) != 1 or len(outs) != 1:
        return None
    source = state.memlet_path(ins[0])[0].src
    target = state.memlet_path(outs[0])[-1].dst
    if not (isinstance(source, nodes.AccessNode) and isinstance(target, nodes.AccessNode)):
        return None
    match = {AugAssignToWCR.input: source, AugAssignToWCR.tasklet: tasklet, AugAssignToWCR.output: target}
    expr = 0
    if entry is not None:
        match[AugAssignToWCR.map_entry] = entry
        match[AugAssignToWCR.map_exit] = state.exit_node(entry)
        expr = 1
    xform = AugAssignToWCR()
    xform.setup_match(state.sdfg, state.parent_graph.cfg_id, state.block_id, match, expr, override=True)
    return xform if xform.can_be_applied(state, expr, state.sdfg, permissive=True) else None


def all_convertible(loop: LoopRegion, names: set[str]) -> bool:
    """Whether every update of every container in ``names`` becomes WCR: the loop maps only with all of them."""
    return all(xform is not None for name in names for st in loop.states() for _, xform in updates_of(st, name))


def convert_updates(loop: LoopRegion, name: str) -> int:
    """Turn every update of ``name`` in ``loop`` into WCR; :returns: how many."""
    converted = 0
    while True:
        for state in loop.states():
            xform = next((x for _, x in updates_of(state, name) if x is not None), None)
            if xform is not None:
                xform.apply(state, state.sdfg)
                converted += 1
                break
        else:
            return converted


def writes_move_with_the_iteration(loop: LoopRegion, name: str) -> bool:
    """Whether every write of ``name`` addresses through the loop variable or a body-defined symbol."""
    moving = loop_analysis.body_local_symbols(loop) | {loop.loop_variable}
    found = False
    for state in loop.states():
        for node in state.data_nodes():
            if node.data != name:
                continue
            for edge in state.in_edges(node):
                if edge.data.is_empty():
                    continue
                subset = edge.data.get_dst_subset(edge, state)
                if subset is None or not {str(sym) for sym in subset.free_symbols} & moving:
                    return False
                found = True
    return found


def wcr_writes(loop: LoopRegion) -> dict[str, int]:
    """Per container, how many tasklets in ``loop`` write it with WCR (converted now or by an earlier run)."""
    counts: dict[str, int] = {}
    for state in loop.states():
        for tasklet in [n for n in state.nodes() if isinstance(n, nodes.Tasklet)]:
            for edge in state.out_edges(tasklet):
                if not edge.data.is_empty() and edge.data.wcr is not None:
                    counts[edge.data.data] = counts.get(edge.data.data, 0) + 1
    return counts


def carried_accumulation_to_wcr(sdfg: SDFG) -> int:
    """Turn refused loops' in-place ``X[s] = X[s] + r`` updates into WCR so they map; how many."""
    ForwardValues().apply_pass(sdfg, {})
    converted = 0
    for entry in index_loops(sdfg):
        loop = entry.loop
        updated = updated_containers(loop)
        wcr_counts = wcr_writes(loop)
        if not updated and not wcr_counts:
            continue
        names = rescuing_wcr(
            loop,
            lambda r: (
                r.kind is Refusal.NON_UNIQUE_WRITE
                and (r.container in updated or r.container in wcr_counts)
                and writes_move_with_the_iteration(loop, r.container)
                and only_read_modify_written(loop, r.container)
            ),
        )
        if names:
            if all_convertible(loop, names):
                converted += sum(wcr_counts.get(name, 0) for name in names)
                for name in sorted(names):
                    converted += convert_updates(loop, name)
        elif loop_parallelizes(loop):
            # Already parallelizes on converted updates: report them so the watched mapping site fires.
            ready = {
                n for n in wcr_counts if writes_move_with_the_iteration(loop, n) and only_read_modify_written(loop, n)
            }
            if ready and all_convertible(loop, ready):
                converted += sum(wcr_counts[name] for name in ready)
    return converted


class FoldCombines(ppl.Pass):
    """Fold every identity seed and every ``X[s] = op(X[s], Reduce(op, A))`` into its Reduce (:func:`fold_seed`,
    :func:`fold_combine`): the seeds and combines late forwarding exposes after recognize (velocity's
    ``max_vcfl_dyn``)."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & ppl.Modifies.Nodes)

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        # A combine folds only into a Reduce that carries its identity, not a seed store before it
        return (fold_identity_seeds(sdfg) + fold_combines(sdfg)) or None


@properties.make_properties
class LiftReductions(ArgReductionLift, ppl.Pass):
    """Lift every loop-carried reduction the analysis finds, one row at a time.

    For every loop, :func:`carried_values` plus :func:`classify` decide the row; then each planned row's
    rewrite runs whole-SDFG. Whole-SDFG dispatch re-matches on the current graph, so planning on the
    pre-normalization IR stays safe and no loop handle goes stale across rewrites. The logical rewrite always runs
    whole-SDFG: a nested loop's truth stores belong to its outer counter loop and never enter the carried plan.
    When the raw plan is empty the pass folds scalar copies once and plans again, then handles existing seeds,
    combines, and logical stores. Runs last in recognize: it fuses refused chains, lifts what they leave,
    and folds the seeds and combines its lifts create.
    """

    CATEGORY: str = "Canonicalization"

    phase = properties.EnumProperty(
        dtype=ReductionPhase, default=ReductionPhase.ALL, desc="Reduction pipeline position."
    )
    carried_probe = properties.Property(dtype=bool, default=False, desc="Also convert refused in-place updates to WCR.")
    permissive = properties.Property(dtype=bool, default=False, desc="Use permissive scalar-reduction matching.")
    prefer = properties.Property(
        dtype=str, default="reduce-libnode", choices=["reduce-libnode", "wcr-scalar"], desc="Scalar reduction lowering."
    )
    chunk = properties.Property(
        dtype=int, default=1 << 20, desc="Iterations per find-first block; zero means one block."
    )
    tie_break = properties.Property(
        dtype=str,
        default="infer",
        choices=["infer", "first", "last"],
        desc="Which equal extreme's index an arg-reduction keeps: infer it from guard strictness, or pin first/last.",
    )

    def __init__(
        self,
        phase: ReductionPhase = ReductionPhase.ALL,
        carried_probe: bool = False,
        only: list[LoopRegion] | None = None,
        permissive: bool = False,
        prefer: str = "reduce-libnode",
        chunk: int = 1 << 20,
        tie_break: str = "infer",
    ) -> None:
        """Configure the reduction family or one of its phases.

        :param phase: Pipeline position to run; ``ALL`` runs the whole family.
        :param carried_probe: Also convert refused loops' in-place updates to WCR.
        :param only: Restrict scalar or arg reductions to these loops.
        :param permissive: Permit the scalar row's less restrictive matching.
        :param prefer: Scalar lowering, ``reduce-libnode`` or ``wcr-scalar``.
        :param chunk: Iterations per find-first search block; zero searches in one block.
        :param tie_break: Equal-extreme index rule: ``infer``, ``first``, or ``last``.
        """
        super().__init__()
        self.phase = phase
        self.carried_probe = carried_probe
        self._only = only
        self.permissive = permissive
        self.prefer = prefer
        self.chunk = chunk
        self.tie_break = tie_break

    def modifies(self) -> ppl.Modifies:
        """:returns: the graph elements this phase may rewrite."""
        if self.phase is ReductionPhase.ARG_REDUCTIONS:
            return ppl.Modifies.CFG | ppl.Modifies.Descriptors | ppl.Modifies.Nodes | ppl.Modifies.Memlets
        return ppl.Modifies.Everything | ppl.Modifies.States

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        """:returns: whether another pipeline modification makes this phase relevant again."""
        if self.phase is ReductionPhase.ARG_REDUCTIONS:
            return False
        return bool(modified & ppl.Modifies.CFG)

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: how many rewrites and normalizations ran, or ``None`` when nothing was planned."""
        if self.phase is ReductionPhase.MASK_GUARDS:
            return mask_guards(sdfg) or None
        if self.phase is ReductionPhase.FIND_FIRST:
            return FindFirstLift(self.chunk).apply(sdfg) or None
        if self.phase is ReductionPhase.ARG_REDUCTIONS:
            return self.apply_arg_reductions(sdfg, pipeline_results) or None
        if self.phase is ReductionPhase.ACCUMULATOR_CHAINS:
            return accumulator_copies_to_wcr(sdfg)
        if self.phase is ReductionPhase.SCALARS:
            return lift_scalar_reductions(sdfg, permissive=self.permissive, prefer=self.prefer, only=self._only)
        planned = self.reduction_plan(sdfg, pipeline_results)
        folded = 0
        if not planned:
            # The array row reads through scalar copies, which
            # hide the carried update from the plan: fold once and look again before giving up.
            folded = ForwardValues(scopes=False).apply_pass(sdfg, pipeline_results) or 0
            if folded:
                planned = self.reduction_plan(sdfg, pipeline_results)
        rows = {row for _, _, row in planned}
        # The probe runs only at its watched site, on the read-only plan before any mutating step.
        probed = carried_accumulation_to_wcr(sdfg) if self.carried_probe else 0
        if not planned:
            # Existing reductions may still hold their seed or combine even with no loop left to lift.
            folded += fold_identity_seeds(sdfg)
            folded += fold_combines(sdfg)
        lifted = folded + probed
        # A guard on a coefficient becomes a masked read before the reductions lift. An opaque
        # guard never parses, so the masked rewrite (which parses condition text itself) is skipped when any
        # planned masked row guards opaquely; the other rewrites refuse such shapes on their own.
        masked = [value for _, value, row in planned if row is Row.MASKED_REDUCE]
        if masked and not any(guard_is_opaque(value.guard) for value in masked):
            lifted += mask_guards(sdfg)
        created = 0
        if Row.REDUCE in rows:
            lifted += fuse_chained_increments(sdfg)
            before = lifted
            lifted += self.lift_plain(sdfg, pipeline_results)
            created = lifted - before
        if Row.ARG_REDUCE in rows:
            before = lifted
            lifted += self.apply_arg_reductions(sdfg, pipeline_results)
            created += lifted - before
        if Row.MASKED_REDUCE in rows:
            lifted += lift_masked(sdfg, pipeline_results)
        # The array rewrite runs ungated: the carried analysis misses the multi-accumulator map shape it lifts, and
        # its own predicates (``bounds_are_concrete`` above all) refuse the rest -- the logical row runs ungated too.
        lifted += self.lift_array(sdfg, pipeline_results)
        # The logical rewrite runs ungated: truth stores of a nested loop belong to the outer
        # loop (whose counter they do not index).
        lifted += lift_logical(sdfg)
        if Row.FIND_FIRST in rows:
            lifted += FindFirstLift(self.chunk).apply(sdfg)
        # Normalize only reductions this family created: folding a scatter combine early pins its
        # fallback loop before the versioning and accumulator lifts can recognize it.
        if created:
            lifted += fold_identity_seeds(sdfg)
            lifted += fold_combines(sdfg)
        return lifted or None

    def reduction_plan(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> list[tuple[LoopRegion, Carried, Row]]:
        """Every ``(loop, carried value, row)`` with a reduction row, outer loops first. Reads only."""
        return plan_rows(sdfg, pipeline_results, lambda value, siblings: classify(value, siblings=siblings))

    def lift_plain(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int:
        """Lift scalar accumulations, normalizing first when the matcher refuses the raw shape.

        A refused first attempt retries after ``LiftPreprocess``.
        """
        lifted = lift_scalar_reductions(sdfg, permissive=self.permissive, prefer=self.prefer, only=self._only) or 0
        if lifted:
            return lifted
        preprocessed = LiftPreprocess().apply_pass(sdfg, pipeline_results) or 0
        lifted += preprocessed
        if preprocessed:
            lifted += lift_scalar_reductions(sdfg, permissive=self.permissive, prefer=self.prefer, only=self._only) or 0
        return lifted

    def lift_array(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int:
        """Lift in-place array reductions to WCR, folding the scalar copies the matcher reads through.

        A loop whose trip count is symbolic is refused on cost (``bounds_are_concrete``);
        so is a symbolic map range, in :func:`carried_update`.
        """
        lifted = ForwardValues(scopes=False).apply_pass(sdfg, pipeline_results) or 0
        for entry in candidate_loops(sdfg, pipeline_results):
            loop = entry.loop
            if loop.pinned_sequential or not loop.loop_variable or not bounds_are_concrete(loop):
                continue
            # A rewrite may fission its state, so the updates are found afresh after each one.
            while (update := carried_update(loop)) is not None:
                state, xform = update
                xform.apply(state, state.sdfg)
                lifted += 1
        return lifted
