# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Match and rewrite argmax/argmin loops for ``LiftReductions``' arg-reduction row."""

import ast
import copy
import functools
import operator
import re
from typing import Any, ClassVar, NamedTuple, TypeVar

import numpy as np
import sympy
from ordered_set import OrderedSet

import dace
from dace import SDFG, data, dtypes, properties, subsets, symbolic
from dace import memlet as mm
from dace.frontend.python import astutils
from dace.libraries.standard.nodes import ArgReduce
from dace.libraries.standard.nodes.reduce import Reduce
from dace.optionals import required
from dace.sdfg import nodes
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    BreakBlock,
    ConditionalBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    SDFGState,
    is_written,
)
from dace.sdfg.tasklet_utils import tasklet_assignment
from dace.subsets import as_range
from dace.symbolic import as_expr, simplified
from dace.transformation.dataflow.wcr_conversion import AugAssignToWCR
from dace.transformation.passes import parse_or_none
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.analysis.array_facts import scalar_like
from dace.transformation.passes.analysis.recurrence import (
    GUARDED_FOLDS,
    MIRRORED_CMP,
    GuardedUpdate,
    extreme_wcr,
    guarded_update,
)
from dace.transformation.passes.canonicalize.idiom_recognition.candidates import candidate_loops
from dace.transformation.passes.canonicalize.induction_variable_substitution import staged_iedge_rhs
from dace.transformation.passes.canonicalize.normalization.normalize_wcr import with_wcr

#: ``(start, end, conditional block, guard, true branch)`` of an ascending, break-free guarded loop.
LoopSkeleton = tuple[
    symbolic.SymbolicType, symbolic.SymbolicType, ConditionalBlock, properties.CodeBlock, ControlFlowRegion
]

#: A comparison operator class, as ``ast`` parses ``gather OP carrier``.
CompareOp = type[ast.cmpop]

BlockT = TypeVar("BlockT", bound=ControlFlowBlock)


#: NaN-propagating fold combine: a NaN replaces the accumulator and a NaN accumulator stays NaN.
NAN_PROPAGATING_WCR: dict[dtypes.ReductionType, str] = {
    dtypes.ReductionType.Max: "lambda a, b: b if (b != b or b > a) else a",
    dtypes.ReductionType.Min: "lambda a, b: b if (b != b or b < a) else a",
}

#: Strict fold combine: keeps the accumulator on ties and NaN, matching the guard.
STRICT_WCR: dict[dtypes.ReductionType, str] = {
    dtypes.ReductionType.Max: "lambda a, b: max(a, b)",
    dtypes.ReductionType.Min: "lambda a, b: min(a, b)",
}


# What ``pystr_to_symbolic`` raises on arbitrary tasklet or condition text it cannot read.
class PartialReduction(NamedTuple):
    """A reduction nest folding into one element ``carrier[K]``."""

    loops: list[LoopRegion]
    parent: ControlFlowRegion
    carrier: str
    carrier_subset: subsets.Range
    source: str
    source_subset: subsets.Range
    wcr: str
    extents: list[tuple[Any, Any]]


class MaskedArgReduction(NamedTuple):
    """A guarded masked arg-reduction, with its optional independent column loop and wired guard reads."""

    reduced: LoopRegion
    column: LoopRegion | None
    carrier: str
    carrier_subset: subsets.Range
    index: str
    index_subset: subsets.Range
    guard: str  # every guard read is a connector in ``inputs``
    gather: ast.Subscript
    wired_gather: str
    wired_seed: str
    inputs: dict[str, mm.Memlet]
    op: dtypes.ReductionType
    last_wins: bool
    start: Any
    end: Any
    offset: Any = 0  # stored index is ``loop_var + offset``


class _Match(NamedTuple):
    """A matched argmax/argmin loop."""

    op: dtypes.ReductionType
    loop: LoopRegion
    parent: ControlFlowRegion
    carrier_name: str
    carrier_kind: str
    carrier_subset: subsets.Range | None
    input_array: str
    iter_start: Any
    iter_end: Any
    idx_carrier_name: str | None = None
    transform: str | None = None  # unary gather transform or None
    gather_base: Any = 0
    gather_coeff: Any = 1
    last_wins: bool = False
    keeps_seed: bool = False  # fold starts from carrier value, not a gathered element
    stride: Any = 1  # loop stride; only value folds use a non-unit stride
    idx_offset: Any = 0  # index carrier is ``loop_var + idx_offset``


class _Match2D(NamedTuple):
    """A matched contiguous arg-reduction over a perfect nest of depth ``>= 2``."""

    op: dtypes.ReductionType
    loops: list[LoopRegion]
    parent: ControlFlowRegion
    carrier_name: str
    idx_names: list[str]
    input_array: str
    shape: list[Any]
    last_wins: bool = False


class MatchPredIndex(NamedTuple):
    """A matched "last index at which a predicate holds" loop."""

    loop: LoopRegion
    parent: ControlFlowRegion
    idx_carrier: str
    seed: Any
    guard_code: str
    guard_inputs: list[tuple[str, mm.Memlet]]
    iter_start: Any
    iter_end: Any
    offset: Any = 0  # carrier is ``loop_var + offset``


class GuardReadWiring(ast.NodeTransformer):
    """Replace every data read in a predicate guard by a tasklet input connector."""

    def __init__(self, sdfg: SDFG, loop: LoopRegion) -> None:
        self.sdfg = sdfg
        self.loop = loop
        self.reads: dict[str, tuple[str, mm.Memlet]] = {}
        self.refused = False

    def connector(self, key: str, array: str, subset: subsets.Range) -> ast.Name:
        entry = self.reads.get(key)
        if entry is None:
            entry = (f"__guard{len(self.reads)}", mm.Memlet(data=array, subset=subset))
            self.reads[key] = entry
        return ast.Name(id=entry[0], ctx=ast.Load())

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        if not (isinstance(node.value, ast.Name) and node.value.id in self.sdfg.arrays):
            self.refused = True
            return node
        array = node.value.id
        indices = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        # One index per dimension: a rank mismatch would emit a subset of the wrong dimensionality.
        if len(indices) != len(self.sdfg.arrays[array].shape) or any(
            isinstance(idx, (ast.Slice, ast.List, ast.Starred)) for idx in indices
        ):
            self.refused = True
            return node
        positions = [self.position(ast.unparse(idx)) for idx in indices]
        if any(pos is None for pos in positions):
            self.refused = True
            return node
        key = f"{array}[{', '.join(str(pos) for pos in positions)}]"
        return ast.copy_location(self.connector(key, array, subsets.Range([(pos, pos, 1) for pos in positions])), node)

    def position(self, idx_str: str) -> Any | None:
        """The single array position a guard read touches -- affine in the loop variable, or wholly loop-invariant."""
        idx = parse_or_none.parse_or_none(idx_str)
        if idx is None:
            return None
        loop_var = symbolic.pystr_to_symbolic(self.loop.loop_variable)
        if loop_var in idx.free_symbols:
            # Reuse affine gather parser so indirect indices are refused consistently.
            aff = ArgReductionLift._affine_index_in_loop_var(idx_str, self.loop.loop_variable, self.loop)
            if aff is None:
                return None
            base, coeff = aff
            return symbolic.simplify(base + coeff * loop_var)
        assigned: OrderedSet[str] = OrderedSet()
        for e in self.loop.all_interstate_edges():
            assigned.update((e.data.assignments or {}).keys())
        if any(str(s) in assigned for s in idx.free_symbols):
            return None  # per-iteration symbols are not loop-invariant
        return symbolic.simplify(idx)

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id not in self.sdfg.arrays:
            return node
        desc = self.sdfg.arrays[node.id]
        if not (scalar_like(desc)):
            self.refused = True
            return node
        return ast.copy_location(self.connector(node.id, node.id, subsets.Range([(0, 0, 1)])), node)


#: Right-hand operand values that make a binary op the identity on its left operand.
IDENTITY_RHS: tuple[tuple[type[ast.operator], int], ...] = ((ast.Add, 0), (ast.Sub, 0), (ast.Mult, 1), (ast.Div, 1))
#: ... and the mirrored form, for the commutative ops only.
IDENTITY_LHS: tuple[tuple[type[ast.operator], int], ...] = ((ast.Add, 0), (ast.Mult, 1))


def scalar_assignments(state: SDFGState, sdfg: SDFG) -> dict[str, str] | None:
    """``{array: rhs}`` when ``state`` holds only input-free tasklets ``array = rhs`` into scalar-like arrays."""
    writes: dict[str, str] = {}
    tasklets = [n for n in state.nodes() if isinstance(n, nodes.Tasklet)]
    if not tasklets or state.number_of_nodes() != 2 * len(tasklets):
        return None
    for task in tasklets:
        stmt = tasklet_assignment(task)
        if stmt is None or state.in_degree(task) > 0 or state.out_degree(task) != 1:
            return None
        edge = state.out_edges(task)[0]
        if (
            not isinstance(edge.dst, nodes.AccessNode)
            or edge.dst.data in writes
            or not scalar_like(sdfg.arrays[edge.dst.data])
            or not (isinstance(stmt.targets[0], ast.Name) and stmt.targets[0].id == edge.src_conn)
        ):
            return None
        writes[edge.dst.data] = ast.unparse(stmt.value)
    return writes


class ScalarNameSubstitution(ast.NodeTransformer):
    """Replace names with parsed expressions; report failure on an unparseable binding."""

    def __init__(self, bindings: dict[str, str]) -> None:
        self.bindings = bindings
        self.ok = True

    def visit_Name(self, node: ast.Name) -> ast.AST:
        expr = self.bindings.get(node.id)
        if expr is None:
            return node
        try:
            replacement = ast.parse(expr, mode="eval").body
        except SyntaxError:
            self.ok = False
            return node
        return ast.copy_location(replacement, node)


def substitute_scalar_names(expr: str, bindings: dict[str, str]) -> str | None:
    """``expr`` with every bound name replaced by its expression text, or ``None`` if it does not parse."""
    if not bindings:
        return expr
    try:
        tree = ast.parse(expr, mode="eval").body
    except SyntaxError:
        return None
    rewriter = ScalarNameSubstitution(bindings)
    tree = rewriter.visit(tree)
    if not rewriter.ok:
        return None
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)


def subset_index_text(subset: Any) -> str | None:
    """Comma-separated index text when ``subset`` selects one element, else ``None``."""
    if subset is None:
        return None
    try:
        ranges = as_range(subset).ranges
    except (TypeError, ValueError, KeyError):
        return None
    parts = []
    for lo, hi, _ in ranges:
        try:
            if symbolic.simplify(as_expr(hi) - as_expr(lo)) != 0:
                return None
        except (TypeError, ValueError):
            return None
        parts.append(symbolic.symstr(lo))
    return ", ".join(parts) if parts else None


def state_scalar_writes(state: SDFGState, sdfg: SDFG) -> dict[str, str] | None:
    """``{scalar: expr}`` for every scalar-like sink of ``state``, traced through pure dataflow to array subscripts."""
    visited_nodes: set[int] = set()
    visited_edges: set[int] = set()
    memo: dict[int, str | None] = {}
    active: set[int] = set()

    def edge_source_value(edge: Any, src: nodes.AccessNode) -> str | None:
        desc = sdfg.arrays.get(src.data)
        if desc is None:
            return None
        visited_nodes.add(id(src))
        if scalar_like(desc):
            return access_value(src)
        try:
            sub = edge.data.get_src_subset(edge, state)
        except (AttributeError, KeyError, ValueError):
            return None
        index = subset_index_text(sub)
        return None if index is None else f"{src.data}[{index}]"

    def tasklet_value(task: nodes.Tasklet) -> str | None:
        if id(task) in memo:
            return memo[id(task)]
        if id(task) in active:
            return None
        active.add(id(task))
        visited_nodes.add(id(task))
        if task.side_effects or task.code.language != dtypes.Language.Python or len(task.out_connectors) != 1:
            active.discard(id(task))
            memo[id(task)] = None
            return None
        stmt = tasklet_assignment(task)
        out_conn = next(iter(task.out_connectors))
        if (
            stmt is None
            or len(stmt.targets) != 1
            or not isinstance(stmt.targets[0], ast.Name)
            or stmt.targets[0].id != out_conn
        ):
            active.discard(id(task))
            memo[id(task)] = None
            return None
        conn_exprs: dict[str, str] = {}
        for edge in state.in_edges(task):
            if edge.dst_conn in conn_exprs or edge.data is None or edge.data.is_empty() or edge.data.wcr is not None:
                active.discard(id(task))
                memo[id(task)] = None
                return None
            if not isinstance(edge.src, nodes.AccessNode):
                active.discard(id(task))
                memo[id(task)] = None
                return None
            value = edge_source_value(edge, edge.src)
            if value is None:
                active.discard(id(task))
                memo[id(task)] = None
                return None
            visited_edges.add(id(edge))
            conn_exprs[edge.dst_conn] = value
        if set(conn_exprs) != set(task.in_connectors or {}):
            active.discard(id(task))
            memo[id(task)] = None
            return None
        rewriter = ScalarNameSubstitution(conn_exprs)
        expr = rewriter.visit(copy.deepcopy(stmt.value))
        if not rewriter.ok:
            active.discard(id(task))
            memo[id(task)] = None
            return None
        ast.fix_missing_locations(expr)
        result = ast.unparse(expr)
        active.discard(id(task))
        memo[id(task)] = result
        return result

    def access_value(node: nodes.AccessNode) -> str | None:
        if id(node) in memo:
            return memo[id(node)]
        if id(node) in active:
            return None
        active.add(id(node))
        visited_nodes.add(id(node))
        ins = state.in_edges(node)
        if not ins:
            active.discard(id(node))
            memo[id(node)] = node.data
            return node.data
        if len(ins) != 1:
            active.discard(id(node))
            memo[id(node)] = None
            return None
        edge = ins[0]
        if edge.data is None or edge.data.is_empty() or edge.data.wcr is not None:
            active.discard(id(node))
            memo[id(node)] = None
            return None
        visited_edges.add(id(edge))
        src = edge.src
        if isinstance(src, nodes.Tasklet):
            value = tasklet_value(src)
        elif isinstance(src, nodes.AccessNode):
            value = edge_source_value(edge, src)
        else:
            value = None
        active.discard(id(node))
        memo[id(node)] = value
        return value

    sinks = list(state.sink_nodes())
    if not sinks:
        return None
    writes: dict[str, str] = {}
    for sink in sinks:
        if not isinstance(sink, nodes.AccessNode) or sink.data in writes:
            return None
        desc = sdfg.arrays.get(sink.data)
        if desc is None or not scalar_like(desc):
            return None
        value = access_value(sink)
        if value is None:
            return None
        writes[sink.data] = value
    if visited_nodes != {id(node) for node in state.nodes()} or visited_edges != {id(edge) for edge in state.edges()}:
        return None
    return writes


def write_index_arrays(state: SDFGState, idx_buf: nodes.AccessNode, rhs_of: dict[str, str]) -> None:
    """Add one tasklet per ``array: rhs`` that writes ``rhs`` (over the connector ``__idx`` of ``idx_buf``) into it."""
    for array, rhs in rhs_of.items():
        task = state.add_tasklet(f"write_{array}", {"__idx": None}, {"__out": None}, f"__out = {rhs}")
        state.add_edge(idx_buf, None, task, "__idx", mm.Memlet(data=idx_buf.data, subset="0"))
        state.add_edge(task, "__out", state.add_write(array), None, mm.Memlet(data=array, subset="0"))


def strip_identity(expr: ast.AST) -> ast.AST:
    """``expr`` with outer identity arithmetic (``+ 0``, ``- 0``, ``* 1``, ``/ 1``) peeled off."""
    while isinstance(expr, ast.BinOp):
        right, left = expr.right, expr.left
        if (
            isinstance(right, ast.Constant)
            and isinstance(right.value, (int, float))
            and not isinstance(right.value, bool)
            and any(isinstance(expr.op, op) and right.value == v for op, v in IDENTITY_RHS)
        ):
            expr = left
            continue
        if (
            isinstance(left, ast.Constant)
            and isinstance(left.value, (int, float))
            and not isinstance(left.value, bool)
            and any(isinstance(expr.op, op) and left.value == v for op, v in IDENTITY_LHS)
        ):
            expr = right
            continue
        return expr
    return expr


def bound_expression(text: str, bindings: dict[str, str]) -> ast.expr | None:
    """``text`` parsed, with a bare name replaced by its binding until it is no longer a bound name."""
    seen: set[str] = set()
    try:
        tree = ast.parse(text, mode="eval").body
        while isinstance(tree, ast.Name) and tree.id in bindings and tree.id not in seen:
            seen.add(tree.id)
            tree = ast.parse(bindings[tree.id], mode="eval").body
    except SyntaxError:
        return None
    return tree


def replace_loop(
    parent: ControlFlowRegion,
    loop: ControlFlowBlock,
    first: ControlFlowBlock,
    last: ControlFlowBlock,
    drop: tuple[str, ...] = (),
    bind: dict[str, str] | None = None,
) -> None:
    """Replace ``loop`` with ``first .. last``, dropping ``drop`` binds and optionally adding ``bind``."""
    for edge in list(parent.in_edges(loop)):
        data = edge.data
        if drop:
            kept = {name: value for name, value in (data.assignments or {}).items() if name not in drop}
            data = dace.InterstateEdge(condition=data.condition, assignments=kept)
        parent.add_edge(edge.src, first, data)
        parent.remove_edge(edge)
    if bind is not None:
        bind_state = parent.add_state(f"{loop.label}_bind")
        parent.add_edge(last, bind_state, dace.InterstateEdge(assignments=bind))
        last = bind_state
    for edge in list(parent.out_edges(loop)):
        parent.add_edge(last, edge.dst, edge.data)
        parent.remove_edge(edge)
    parent.remove_node(loop)


def neutral_extreme(numeric_type: type, op: dtypes.ReductionType) -> int | float:
    """The neutral element of a Max (most negative value) or Min (most positive value) over ``numeric_type``."""
    limits = np.finfo(numeric_type) if np.issubdtype(numeric_type, np.floating) else np.iinfo(numeric_type)
    return numeric_type(limits.min if op == dtypes.ReductionType.Max else limits.max).item()


class ArgReductionLift:
    """Arg-reduction matching and rewriting mixed into ``LiftReductions``."""

    tie_break: str
    _only: list[LoopRegion] | None

    def _resolve_last_wins(self, op_ast: CompareOp, has_index: bool) -> bool:
        """Whether ties keep the last occurrence (True) or the first (False), from ``tie_break`` or guard strictness."""
        if not has_index:
            return False
        if self.tie_break == "first":
            return False
        if self.tie_break == "last":
            return True
        return op_ast in (ast.GtE, ast.LtE)

    def _contains_break(self, block: ControlFlowBlock) -> bool:
        """Whether ``block`` contains a :class:`BreakBlock` anywhere beneath it."""
        if isinstance(block, BreakBlock):
            return True
        if isinstance(block, ConditionalBlock):
            return any(self._contains_break(br) for condition, br in block.branches)
        if isinstance(block, ControlFlowRegion):
            return any(self._contains_break(n) for n in block.nodes())
        return False

    def apply_arg_reductions(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Lift every selected arg-reduction; return how many loops changed, or ``None``."""
        rewritten = 0
        only = None if self._only is None else {id(loop) for loop in self._only}
        if only is not None and not only:
            return None
        replaced: set[int] = set()  # regions removed by earlier rewrites
        for entry in candidate_loops(sdfg, pipeline_results):
            sd, region = entry.owner, entry.loop
            if not region.loop_variable:
                continue
            if only is not None and id(region) not in only:
                continue
            # Stale snapshot: a prior rewrite may have removed this loop or its parent.
            if region.parent_graph is None or region not in region.parent_graph.nodes() or id(region) in replaced:
                continue
            # Both matchers gate on this skeleton; its break check walks the body.
            skeleton = self.guarded_loop_skeleton(region, sd)
            m = self._match(region, sd, skeleton) if skeleton is not None else None
            if m is not None:
                self._rewrite(m, sd)
                rewritten += 1
                continue
            # Contiguous nested argmax of any depth.
            m2 = self._match_2d(region, sd)
            if m2 is not None:
                self._rewrite_2d(m2, sd)
                replaced.update(id(r) for r in region.all_control_flow_regions())
                rewritten += 1
                continue
            # Predicate-index loop with no value carrier.
            mp = self.match_predicate_index(region, sd, skeleton) if skeleton is not None else None
            if mp is not None:
                self.rewrite_predicate_index(mp, sd)
                rewritten += 1
                continue
            # Max/min/any/all fold into one element, nested to any depth.
            mr = self.match_partial_reduction(region, sd)
            if mr is not None:
                self.rewrite_partial_reduction(mr, sd)
                replaced.update(id(r) for r in region.all_control_flow_regions())
                rewritten += 1
                continue
            # Masked argmin/argmax into array elements.
            ma = self.match_masked_arg(region, sd)
            if ma is not None:
                replaced.update(id(r) for r in region.all_control_flow_regions())
                self.rewrite_masked_arg(ma, sd)
                rewritten += 1
        return rewritten or None

    def reaches_before(self, loop: LoopRegion, source: ControlFlowBlock, target: ControlFlowBlock) -> bool:
        """Whether ``source`` reaches ``target`` along the loop body's control flow."""
        seen: set[int] = set()
        stack = [source]
        while stack:
            block = stack.pop()
            if block is target:
                return True
            if id(block) in seen:
                continue
            seen.add(id(block))
            stack.extend(edge.dst for edge in loop.out_edges(block))
        return False

    def prep_scalar_bindings(self, loop: LoopRegion, sdfg: SDFG, cond_block: ConditionalBlock) -> dict[str, str]:
        """Scalar guard temps written by the loop body's pre-guard state, as ``{name: expression}``."""
        bindings: dict[str, str] = {}
        for block in loop.nodes():
            if not isinstance(block, SDFGState) or len(block.nodes()) == 0:
                continue
            if not self.reaches_before(loop, block, cond_block):
                return {}
            writes = state_scalar_writes(block, sdfg)
            if writes is None:
                return {}
            for name, expr in writes.items():
                if name in bindings:
                    return {}
                bindings[name] = expr
        return bindings

    @staticmethod
    def scalar_read_outside(
        region: AbstractControlFlowRegion, sdfg: SDFG, names: set[str], entry_edges: list[Any] | None = None
    ) -> bool:
        """Whether anything outside ``region`` and ``entry_edges`` reads one of ``names``."""
        if not names:
            return False
        inside = {id(block) for block in region.all_control_flow_blocks(recursive=True)} | {id(region)}
        inside_edges = {id(edge) for edge in region.all_interstate_edges(recursive=True)}
        inside_edges.update(id(edge) for edge in entry_edges or [])
        for edge in sdfg.all_interstate_edges(recursive=True):
            if id(edge) not in inside_edges and edge.data.read_symbols() & names:
                return True
        for block in sdfg.all_control_flow_blocks(recursive=True):
            if id(block) in inside:
                continue
            if isinstance(block, SDFGState):
                if any(
                    node.data in names and any(not edge.data.is_empty() for edge in block.out_edges(node))
                    for node in block.data_nodes()
                ):
                    return True
            elif isinstance(block, LoopRegion):
                codes = (block.init_statement, block.loop_condition, block.update_statement)
                if any(code is not None and {str(s) for s in code.get_free_symbols()} & names for code in codes):
                    return True
            elif isinstance(block, ConditionalBlock):
                if any(
                    condition is not None and {str(s) for s in condition.get_free_symbols()} & names
                    for condition, _ in block.branches
                ):
                    return True
        return False

    def guarded_loop_skeleton(self, loop: LoopRegion, sdfg: SDFG | None = None) -> LoopSkeleton | None:
        """The gate every payload analysis in this pass shares."""
        # Check body shape before expensive bound parses and the break walk.
        cond_block = None
        prep_states: list[SDFGState] = []
        for b in loop.nodes():
            if isinstance(b, ConditionalBlock):
                if cond_block is not None:
                    return None
                cond_block = b
            elif isinstance(b, SDFGState):
                if len(b.nodes()) > 0:
                    prep_states.append(b)
            else:
                return None
        if cond_block is None or self.stray_assignment(loop, cond_block):
            return None
        if prep_states:
            resolved = sdfg if sdfg is not None else getattr(loop, "sdfg", None)
            if resolved is None:
                return None
            prep_names: set[str] = set()
            for state in prep_states:
                if not self.reaches_before(loop, state, cond_block):
                    return None
                writes = state_scalar_writes(state, resolved)
                if writes is None or any(not resolved.arrays[name].transient for name in writes):
                    return None
                prep_names.update(writes)
            # The lift drops the pre-guard states: only the guard and its true branch may read what they write.
            if self.scalar_read_outside(cond_block, resolved, prep_names, loop.in_edges(cond_block)):
                return None

        non_else = [(c, br) for c, br in cond_block.branches if c is not None]
        if len(non_else) != 1:
            return None
        if any(self._branch_has_content(br) for c, br in cond_block.branches if c is None):
            return None

        if self._contains_break(loop):
            return None
        start = loop_analysis.get_init_assignment(loop)
        end = loop_analysis.get_loop_end(loop)
        stride = loop_analysis.get_loop_stride(loop)
        if start is None or end is None or stride is None:
            return None
        try:
            if int(as_expr(symbolic.simplify(stride))) < 1:
                return None
        except (TypeError, ValueError):
            return None

        guard, true_branch = non_else[0]
        return start, end, cond_block, guard, true_branch

    def _match(self, loop: LoopRegion, sdfg: SDFG, skeleton: LoopSkeleton | None = None) -> _Match | None:
        skeleton = skeleton if skeleton is not None else self.guarded_loop_skeleton(loop, sdfg)
        if skeleton is None:
            return None
        start, end, cond_block, cond_codeblock, true_branch = skeleton
        stride = symbolic.simplify(required(loop_analysis.get_loop_stride(loop)))

        guard = self._guard_comparison(loop, sdfg, cond_block, cond_codeblock, true_branch)
        if guard is None:
            return None
        op_ast, op, gather_sym_name, carrier_name, transform, input_array, gather_base, gather_coeff = guard
        # Non-unit gather coefficient requires the transform+index path; a nonzero base only shifts the slice.
        unit_coeff = bool(symbolic.simplify(gather_coeff) == 1)

        # Classify carrier storage first.
        carrier_kind, carrier_subset = self._classify_carrier(carrier_name, sdfg)
        if carrier_kind is None:
            return None

        prep = self.prep_scalar_bindings(loop, sdfg, cond_block)
        idx_carrier_name = None
        idx_offset: Any = 0
        if carrier_kind in ("scalar", "length_one_array"):
            ok, idx_carrier_name, idx_offset = self.scalar_true_branch_writes(
                true_branch,
                loop,
                sdfg,
                carrier_name,
                transform,
                input_array,
                gather_base,
                gather_coeff,
                prep,
            )
            if not ok:
                # Data-carrier path uses AccessNode chains.
                if transform is not None or not unit_coeff:
                    return None
                for e in true_branch.edges():
                    if e.data.assignments:
                        return None
                true_state = self._extract_singleton_state(true_branch)
                if true_state is None:
                    return None
                if not self._true_state_writes_carrier_from_array(
                    true_state, loop, carrier_name, input_array, gather_base, gather_coeff
                ):
                    return None
                idx_carrier_name, idx_offset = None, 0
        else:
            # Symbol-carrier path uses true-branch assignments, optionally with an index carrier.
            ok, idx_carrier_name, idx_offset = self._symbol_true_branch_writes_carrier(
                true_branch,
                loop,
                carrier_name,
                input_array,
                gather_sym_name,
                gather_base,
                gather_coeff,
                transform=transform,
                sdfg=sdfg,
            )
            if not ok:
                return None
        # Index carrier must be a symbol bound by an edge or a scalar written by the true branch.
        if idx_carrier_name is not None and self._classify_carrier(idx_carrier_name, sdfg)[0] is None:
            return None
        # A strided gather is lowered only by the transform+index path, whose ArgReduce reads the stride.
        has_transform_and_index = transform is not None and idx_carrier_name is not None
        if not unit_coeff and not has_transform_and_index:
            return None
        # Rewrites read array-position slices, so shifted gathers fold directly.
        value_only = transform is None and idx_carrier_name is None
        # Carrier rewrites drop the pre-loop bind and reconstruct the seed at
        # ``base + coeff*(start-1)``, or keep it only on value-only paths.
        keeps_seed = stride != 1 or not self._verify_affine_seed(
            loop,
            sdfg,
            carrier_name,
            idx_carrier_name,
            input_array,
            gather_base,
            gather_coeff,
            start,
            transform,
            idx_offset,
        )
        if keeps_seed and not value_only:
            return None

        # Non-strict guards update on ties (last occurrence); strict guards keep the first.
        last_wins = self._resolve_last_wins(op_ast, idx_carrier_name is not None)

        return _Match(
            op=op,
            loop=loop,
            parent=loop.parent_graph,
            carrier_name=carrier_name,
            carrier_kind=carrier_kind,
            carrier_subset=carrier_subset,
            input_array=input_array,
            iter_start=start,
            iter_end=end,
            idx_carrier_name=idx_carrier_name,
            transform=transform,
            gather_base=gather_base,
            gather_coeff=gather_coeff,
            last_wins=last_wins,
            keeps_seed=keeps_seed,
            stride=stride,
            idx_offset=idx_offset,
        )

    @staticmethod
    def condition_expression(
        loop: LoopRegion, cond_block: ConditionalBlock, cond_codeblock: properties.CodeBlock
    ) -> str:
        """The condition text, with a bare condition name resolved to the binding on its in-edge."""
        text = cond_codeblock.as_string.strip()
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", text):
            for edge in loop.in_edges(cond_block):
                rhs = (edge.data.assignments or {}).get(text)
                if rhs is not None:
                    return str(rhs).strip()
        return text

    def parse_scalar_comparison(
        self, text: str, loop: LoopRegion, sdfg: SDFG
    ) -> tuple[CompareOp, str, str | None, str, Any, Any] | None:
        """Parse ``[f](array[b + c*i]) OP carrier`` in either operand order."""
        try:
            tree = ast.parse(text, mode="eval").body
        except SyntaxError:
            return None
        if not (isinstance(tree, ast.Compare) and len(tree.ops) == 1 and len(tree.comparators) == 1):
            return None
        op_cls = type(tree.ops[0])
        if op_cls not in GUARDED_FOLDS:
            return None

        def gather(node: ast.AST) -> tuple[str, Any, Any, str | None] | None:
            transform = None
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in self.SUPPORTED_TRANSFORMS
                and len(node.args) == 1
                and not node.keywords
            ):
                transform, node = node.func.id, node.args[0]
            elif isinstance(node, ast.Call):
                return None
            if not (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)):
                return None
            array = node.value.id
            if array not in sdfg.arrays:
                return None
            index = node.slice
            if isinstance(index, (ast.Tuple, ast.Slice, ast.List, ast.Starred)):
                return None
            aff = self._affine_index_in_loop_var(ast.unparse(index), loop.loop_variable, loop)
            if aff is None:
                return None
            base, coeff = aff
            return array, base, coeff, transform

        carrier = self._extract_name(tree.comparators[0])
        found = gather(tree.left) if carrier is not None else None
        if found is None:
            carrier = self._extract_name(tree.left)
            found = gather(tree.comparators[0]) if carrier is not None else None
            if found is not None:
                op_cls = MIRRORED_CMP[op_cls]
        if found is None or carrier is None:
            return None
        array, base, coeff, transform = found
        return op_cls, carrier, transform, array, base, coeff

    def scalar_value_matches(
        self,
        rhs: str,
        loop: LoopRegion,
        sdfg: SDFG,
        array: str,
        base: Any,
        coeff: Any,
        transform: str | None,
        prep: dict[str, str],
    ) -> bool:
        """Whether a scalar-carrier value write is the transformed gather of the same array element."""
        text = substitute_scalar_names(rhs, prep)
        if text is None:
            return False
        try:
            tree = ast.parse(text, mode="eval").body
        except SyntaxError:
            return False
        tree = strip_identity(tree)
        if transform is not None:
            if not (
                isinstance(tree, ast.Call)
                and isinstance(tree.func, ast.Name)
                and tree.func.id == transform
                and len(tree.args) == 1
                and not tree.keywords
            ):
                return False
            tree = strip_identity(tree.args[0])
        elif isinstance(tree, ast.Call):
            return False
        if not (isinstance(tree, ast.Subscript) and isinstance(tree.value, ast.Name) and tree.value.id == array):
            return False
        index = tree.slice
        if isinstance(index, (ast.Tuple, ast.Slice, ast.List, ast.Starred)):
            return False
        aff = self._affine_index_in_loop_var(ast.unparse(index), loop.loop_variable, loop)
        if aff is None:
            return False
        value_base, value_coeff = aff
        return bool(symbolic.simplify(value_base - base) == 0 and symbolic.simplify(value_coeff - coeff) == 0)

    def scalar_true_branch_writes(
        self,
        true_branch: ControlFlowBlock,
        loop: LoopRegion,
        sdfg: SDFG,
        carrier: str,
        transform: str | None,
        array: str,
        base: Any,
        coeff: Any,
        prep: dict[str, str],
    ) -> tuple[bool, str | None, Any]:
        """Verify an all-scalar true branch: one state writing the value carrier and optional index carrier."""
        if not isinstance(true_branch, ControlFlowRegion):
            return False, None, 0
        if any(edge.data.assignments or not edge.data.is_unconditional() for edge in true_branch.edges()):
            return False, None, 0
        state = self._extract_singleton_state(true_branch)
        if state is None:
            return False, None, 0
        writes = state_scalar_writes(state, sdfg)
        if writes is None or carrier not in writes:
            return False, None, 0
        if not self.scalar_value_matches(writes[carrier], loop, sdfg, array, base, coeff, transform, prep):
            return False, None, 0
        others = [name for name in writes if name != carrier]
        if len(others) > 1:
            return False, None, 0
        if not others:
            return True, None, 0
        idx_name = others[0]
        idx_text = substitute_scalar_names(writes[idx_name], prep)
        offset = None if idx_text is None else self.loop_var_offset(idx_text, loop)
        if offset is None:
            return False, None, 0
        return True, idx_name, offset

    def _guard_comparison(
        self,
        loop: LoopRegion,
        sdfg: SDFG,
        cond_block: ConditionalBlock,
        cond_codeblock: properties.CodeBlock,
        true_branch: ControlFlowRegion,
    ) -> tuple | None:
        """Parse ``[f](arr[b + c*i]) OP carrier`` into operator, gather, carrier, transform and affine index parts."""
        cond_expr_str = cond_codeblock.as_string.strip()
        prep = self.prep_scalar_bindings(loop, sdfg, cond_block)
        if prep:
            text = substitute_scalar_names(self.condition_expression(loop, cond_block, cond_codeblock), prep)
            parsed = None if text is None else self.parse_scalar_comparison(text, loop, sdfg)
            if parsed is None:
                return None
            op_ast, carrier_name, transform, input_array, gather_base, gather_coeff = parsed
            return op_ast, GUARDED_FOLDS[op_ast], None, carrier_name, transform, input_array, gather_base, gather_coeff
        # Guard comparison may be bound by a symbol or inline.
        inline_gather = None
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", cond_expr_str):
            op_ast, gather_sym_name, carrier_name, transform = self._resolve_tmp_iedge(loop, cond_block, cond_expr_str)
        else:
            op_ast, gather_sym_name, carrier_name, transform = self._parse_comparison(cond_expr_str)
            if op_ast is None:
                # Inline array subscript comparison.
                parsed = self._parse_inline_subscript_comparison(cond_expr_str, loop.loop_variable, loop)
                if parsed is not None:
                    op_ast, inline_gather, carrier_name, transform = parsed
                    gather_sym_name = None
        if op_ast is None or carrier_name is None:
            return None
        # Normalize reversed ``x < a[i]`` to ``a[i] > x``.
        if (
            inline_gather is None
            and transform is None
            and (
                gather_sym_name in sdfg.arrays
                or any(gather_sym_name in e.data.assignments for e in true_branch.all_interstate_edges())
            )
            and self._resolve_gather_iedge(loop, carrier_name, loop.loop_variable, sdfg) is not None
        ):
            gather_sym_name, carrier_name, op_ast = carrier_name, gather_sym_name, MIRRORED_CMP[op_ast]
        op = GUARDED_FOLDS[op_ast]

        # Resolve gather array and affine index from inline subscript or one-level binding.
        if inline_gather is not None:
            input_array, gather_base, gather_coeff = inline_gather
            if input_array not in sdfg.arrays:
                return None
        else:
            if gather_sym_name is None:
                return None
            gather = self._resolve_gather_iedge(loop, gather_sym_name, loop.loop_variable, sdfg)
            if gather is None:
                return None
            input_array, gather_base, gather_coeff = gather
        return op_ast, op, gather_sym_name, carrier_name, transform, input_array, gather_base, gather_coeff

    def _single_child_region(self, region: ControlFlowRegion, want_type: type[BlockT]) -> BlockT | None:
        """Unique child of ``region`` of ``want_type`` when all other children are empty states."""
        found = None
        for b in region.nodes():
            if isinstance(b, want_type):
                if found is not None:
                    return None
                found = b
            elif isinstance(b, SDFGState):
                if len(b.nodes()) > 0:
                    return None
            else:
                return None
        return None if found is None or self.stray_assignment(region, found) else found

    @staticmethod
    def stray_assignment(region: ControlFlowRegion, child: ControlFlowBlock) -> bool:
        """Whether an edge binds a name ``child`` does not read, directly or transitively."""
        bound = {k: str(v) for e in region.edges() for k, v in e.data.assignments.items()}
        if not bound:
            return False
        used = {str(sym) for sym in child.free_symbols}
        pending = dict(bound)
        while hits := [name for name in pending if name in used]:
            for name in hits:
                used |= {str(sym) for sym in symbolic.pystr_to_symbolic(pending.pop(name)).free_symbols}
        return bool(pending)

    def _unit_loop_from_zero(self, loop: LoopRegion) -> tuple[symbolic.SymbolicType, symbolic.SymbolicType] | None:
        """``(start, end)`` for a unit-stride loop starting at 0, else ``None``."""
        start = loop_analysis.get_init_assignment(loop)
        end = loop_analysis.get_loop_end(loop)
        stride = loop_analysis.get_loop_stride(loop)
        if start is None or end is None or stride is None:
            return None
        try:
            if int(as_expr(symbolic.simplify(stride))) != 1:
                return None
        except (TypeError, ValueError):
            return None
        if symbolic.simplify(start) != 0:
            return None
        return start, end

    def _match_2d(self, outer_loop: LoopRegion, sdfg: SDFG) -> _Match2D | None:
        """Match a perfect contiguous n-D arg-reduction over the whole array."""
        if not outer_loop.loop_variable:
            return None
        # Check nest shape before break walk and bound parses.
        nest = self._perfect_nest_to_guard(outer_loop)
        if nest is None:
            return None
        loops, cond_block = nest
        if self.guarded_loop_skeleton(loops[-1], sdfg) is None:
            return None
        # A break makes the nest an early-exit search, not a whole-array reduction.
        if self._contains_break(outer_loop):
            return None
        ranges = [self._unit_loop_from_zero(loop) for loop in loops]
        if any(r is None for r in ranges):
            return None

        non_else = [(c, br) for c, br in cond_block.branches if c is not None]
        else_branches = [(c, br) for c, br in cond_block.branches if c is None]
        if len(non_else) != 1 or any(self._branch_has_content(br) for _, br in else_branches):
            return None
        cond_codeblock, true_branch = non_else[0]
        loop_vars = [loop.loop_variable for loop in loops]
        if len(set(loop_vars)) != len(loop_vars):
            return None
        prep = self.prep_scalar_bindings(loops[-1], sdfg, cond_block)
        if prep:
            raw = self.condition_expression(loops[-1], cond_block, cond_codeblock)
            text = substitute_scalar_names(raw, prep)
            parsed = None if text is None else self.parse_2d_compare(text, loop_vars, sdfg)
            if parsed is None:
                return None
            op_ast, carrier_name, array = parsed
            gather_sym = None
        else:
            cond_expr_str = cond_codeblock.as_string.strip()
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", cond_expr_str):
                op_ast, gather_sym, carrier_name, transform = self._resolve_tmp_iedge(
                    loops[-1], cond_block, cond_expr_str
                )
            else:
                op_ast, gather_sym, carrier_name, transform = self._parse_comparison(cond_expr_str)
            if op_ast is None or transform is not None or carrier_name is None or gather_sym is None:
                return None  # nested path rejects transforms such as abs
            array = self._resolve_gather_2d(loops[-1], gather_sym, loop_vars, sdfg)
            if array is None:
                return None
        # The nest tracks one index per loop: non-strict guards keep the last row-major occurrence.
        last_wins = self._resolve_last_wins(op_ast, True)
        op = GUARDED_FOLDS[op_ast]
        if self._classify_carrier(carrier_name, sdfg)[0] is None:
            return None
        idx_names = self._match_2d_true_branch(true_branch, carrier_name, gather_sym, array, loop_vars, sdfg, prep)
        if idx_names is None:
            return None
        if not self._seeded_at_origin(outer_loop, sdfg, carrier_name, idx_names, array):
            return None
        desc = sdfg.arrays[array]
        if not self._scans_whole_array(desc, ranges):
            return None
        return _Match2D(
            op=op,
            loops=loops,
            parent=outer_loop.parent_graph,
            carrier_name=carrier_name,
            idx_names=idx_names,
            input_array=array,
            shape=list(desc.shape),
            last_wins=last_wins,
        )

    def _perfect_nest_to_guard(self, outer_loop: LoopRegion) -> tuple[list[LoopRegion], ConditionalBlock] | None:
        """The loops of a perfect nest of at least two from ``outer_loop``, and the one conditional block it holds."""
        loops = [outer_loop]
        while True:
            inner = self._single_child_region(loops[-1], LoopRegion)
            if inner is None:
                break
            if not inner.loop_variable:
                return None
            loops.append(inner)
        if len(loops) < 2:
            return None
        conds = [block for block in loops[-1].nodes() if isinstance(block, ConditionalBlock)]
        if len(conds) != 1 or self.stray_assignment(loops[-1], conds[0]):
            return None
        return loops, conds[0]

    def _seeded_at_origin(
        self, outer_loop: LoopRegion, sdfg: SDFG, carrier_name: str, idx_names: list[str], array: str
    ) -> bool:
        """Whether the carriers are seeded with the first element and index zero: the rewrite drops the seeds."""
        preloop = self._collect_preloop_assignments(outer_loop, sdfg)
        if carrier_name not in preloop or any(symbolic.pystr_to_symbolic(preloop.get(n, "1")) != 0 for n in idx_names):
            return False
        position = self._seed_gather_position(preloop[carrier_name], array, None, preloop)
        return position is not None and all(symbolic.pystr_to_symbolic(p) == 0 for p in position.strip("()").split(","))

    @staticmethod
    def _scans_whole_array(desc: data.Data, ranges: list) -> bool:
        """Whether loops over ``ranges`` visit exactly the whole C-contiguous array, so a flat arg-reduce matches."""
        if len(desc.shape) != len(ranges) or not desc.is_packed_c_strides():
            return False
        # Reparse/equalize loop bounds against descriptor shape symbols.
        equalized = symbolic.equalize_symbols_across(*(r[1] for r in ranges), *desc.shape)
        ends, dims = equalized[: len(ranges)], equalized[len(ranges) :]
        if any(symbolic.simplify(end - (dim - 1)) != 0 for end, dim in zip(ends, dims, strict=True)):
            return False
        return subsets.Range([(0, dim - 1, 1) for dim in desc.shape]).is_contiguous_subset(desc)

    def _parse_2d_gather(self, rhs_str: str, loop_vars: list[str]) -> str | None:
        """Return the array name when ``rhs_str`` is exactly ``arr[v0, ..., v(n-1)]`` in ``loop_vars`` order."""
        try:
            tree = ast.parse(str(rhs_str), mode="eval").body
        except SyntaxError:
            return None
        if not isinstance(tree, ast.Subscript) or not isinstance(tree.value, ast.Name):
            return None
        idx = tree.slice
        if not isinstance(idx, ast.Tuple) or len(idx.elts) != len(loop_vars):
            return None
        if not all(isinstance(d, ast.Name) and d.id == var for d, var in zip(idx.elts, loop_vars, strict=True)):
            return None
        return tree.value.id

    def parse_2d_compare(self, text: str, loop_vars: list[str], sdfg: SDFG) -> tuple[CompareOp, str, str] | None:
        """Parse ``array[v0, ..., vn] OP carrier`` with ``loop_vars`` indexing, in either operand order."""
        try:
            tree = ast.parse(text, mode="eval").body
        except SyntaxError:
            return None
        if not (isinstance(tree, ast.Compare) and len(tree.ops) == 1 and len(tree.comparators) == 1):
            return None
        op_cls = type(tree.ops[0])
        if op_cls not in GUARDED_FOLDS:
            return None

        def gather(node: ast.AST) -> str | None:
            if not (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)):
                return None
            array = node.value.id
            if array not in sdfg.arrays:
                return None
            return array if self._parse_2d_gather(ast.unparse(node), loop_vars) == array else None

        carrier = self._extract_name(tree.comparators[0])
        array = gather(tree.left) if carrier is not None else None
        if array is None:
            carrier = self._extract_name(tree.left)
            array = gather(tree.comparators[0]) if carrier is not None else None
            if array is not None:
                op_cls = MIRRORED_CMP[op_cls]
        if array is None or carrier is None:
            return None
        return op_cls, carrier, array

    def parse_2d_value(self, text: str, loop_vars: list[str]) -> str | None:
        """Array name when ``text`` is ``array[v0, ..., vn]`` (identities peeled)."""
        try:
            tree = ast.parse(text, mode="eval").body
        except SyntaxError:
            return None
        tree = strip_identity(tree)
        if not (isinstance(tree, ast.Subscript) and isinstance(tree.value, ast.Name)):
            return None
        return tree.value.id if self._parse_2d_gather(ast.unparse(tree), loop_vars) == tree.value.id else None

    def _resolve_gather_2d(
        self, inner_loop: LoopRegion, gather_sym: str, loop_vars: list[str], sdfg: SDFG
    ) -> str | None:
        """Resolve ``gather_sym := arr[v0, ..., v(n-1)]`` on an innermost loop edge."""
        for e in inner_loop.all_interstate_edges():
            rhs = (e.data.assignments or {}).get(gather_sym)
            if rhs is None:
                continue
            arr = self._parse_2d_gather(rhs, loop_vars)
            if arr is not None and arr in sdfg.arrays:
                return arr
        return None

    def _match_2d_true_branch(
        self,
        true_branch: ControlFlowBlock,
        carrier: str,
        gather_sym: str | None,
        array: str,
        loop_vars: list[str],
        sdfg: SDFG,
        prep: dict[str, str] | None = None,
    ) -> list[str] | None:
        """Verify the true branch binds only ``carrier`` and one index carrier per loop."""
        if not isinstance(true_branch, ControlFlowRegion):
            return None
        prep = prep or {}
        carrier_seen = False
        idx: dict[str, str] = {}
        for e in true_branch.edges():
            for lhs, rhs in (e.data.assignments or {}).items():
                rhs_str = str(rhs).strip()
                if lhs == carrier:
                    text = substitute_scalar_names(rhs_str, prep)
                    if (
                        rhs_str != gather_sym
                        and self._parse_2d_gather(rhs_str, loop_vars) != array
                        and (text is None or self.parse_2d_value(text, loop_vars) != array)
                    ):
                        return None
                    carrier_seen = True
                elif rhs_str in loop_vars and rhs_str not in idx:
                    idx[rhs_str] = lhs
                else:
                    return None
        for n in true_branch.nodes():
            if not isinstance(n, SDFGState):
                return None  # nested control flow unsupported
            if len(n.nodes()) == 0:
                continue
            writes = state_scalar_writes(n, sdfg)
            if writes is None:
                return None
            for name, rhs in writes.items():
                text = substitute_scalar_names(rhs, prep)
                if text is None:
                    return None
                if name == carrier:
                    if carrier_seen or self.parse_2d_value(text, loop_vars) != array:
                        return None
                    carrier_seen = True
                else:
                    if text not in loop_vars or text in idx:
                        return None
                    idx[text] = name
        if not carrier_seen or len(idx) != len(loop_vars):
            return None
        names = [idx[var] for var in loop_vars]
        if len(set(names)) != len(names) or any(self._classify_carrier(name, sdfg)[0] is None for name in names):
            return None
        return names

    def _rewrite_2d(self, m: _Match2D, sdfg: SDFG) -> None:
        """Replace the nest with a flat ArgReduce and decompose the flat index into index carriers."""
        outer_loop = m.loops[0]
        desc = sdfg.arrays[m.input_array]
        symbol_carrier = m.carrier_name in sdfg.symbols
        if symbol_carrier:
            val_buf, _ = sdfg.add_scalar(
                f"_argmax2d_val_{outer_loop.label}", desc.dtype, transient=True, find_new_name=True
            )
            val_target = val_buf
        else:
            val_target = m.carrier_name
        idx_buf, _ = sdfg.add_scalar(
            f"_argmax2d_idx_{outer_loop.label}", dtypes.int64, transient=True, find_new_name=True
        )

        argmax_state = m.parent.add_state(outer_loop.label + "_argreduce2d")

        assignments = {m.carrier_name: val_buf} if symbol_carrier else {}
        array_writes: dict[str, str] = {}
        for t, (name, dim) in enumerate(zip(m.idx_names, m.shape, strict=True)):
            inside = m.shape[t + 1 :]
            stride = symbolic.symstr(symbolic.simplify(functools.reduce(operator.mul, inside))) if inside else None
            if name in sdfg.arrays:
                position = f"__idx // ({stride})" if stride is not None else "__idx"
                array_writes[name] = position if t == 0 else f"({position}) % ({symbolic.symstr(dim)})"
                continue
            position = f"py_floor({idx_buf}, {stride})" if stride is not None else idx_buf
            assignments[name] = position if t == 0 else f"py_mod({position}, {symbolic.symstr(dim)})"
        drop = ([m.carrier_name] if symbol_carrier else []) + [n for n in m.idx_names if n not in array_writes]
        # Drop pre-loop carrier seeds; bind state rebinds symbols.
        replace_loop(m.parent, outer_loop, argmax_state, argmax_state, drop=tuple(drop), bind=assignments or None)

        wv = argmax_state.add_write(val_target)
        wi = argmax_state.add_write(idx_buf)
        node = ArgReduce(
            name=f"{outer_loop.label}_argreduce2d", op=m.op.name.lower(), tie="last" if m.last_wins else "first"
        )
        argmax_state.add_node(node)
        read = argmax_state.add_read(m.input_array)
        in_memlet = mm.Memlet(data=m.input_array, subset=subsets.Range([(0, dim - 1, 1) for dim in desc.shape]))
        argmax_state.add_edge(read, None, node, "_in", in_memlet)
        argmax_state.add_edge(node, "_out_val", wv, None, mm.Memlet(data=val_target, subset=subsets.Range([(0, 0, 1)])))
        argmax_state.add_edge(node, "_out_idx", wi, None, mm.Memlet(data=idx_buf, subset=subsets.Range([(0, 0, 1)])))
        write_index_arrays(argmax_state, wi, array_writes)

    def _branch_has_content(self, branch: ControlFlowBlock) -> bool:
        if not isinstance(branch, ControlFlowRegion):
            return False
        if any(e.data.assignments for e in branch.edges()):
            return True
        return any(not isinstance(n, SDFGState) or len(n.nodes()) > 0 for n in branch.nodes())

    def _parse_compare_node(self, tree: ast.expr) -> tuple[CompareOp | None, str | None, str | None, str | None]:
        """Extract comparison operator, gather, carrier and optional transform from an ``ast.Compare``."""
        if not (isinstance(tree, ast.Compare) and len(tree.ops) == 1 and len(tree.comparators) == 1):
            return None, None, None, None
        op_cls = type(tree.ops[0])
        if op_cls not in GUARDED_FOLDS:
            return None, None, None, None
        transform, lhs_name = self._extract_transform(tree.left)
        rhs_name = self._extract_name(tree.comparators[0])
        if lhs_name is None or rhs_name is None:
            return None, None, None, None
        return op_cls, lhs_name, rhs_name, transform

    def _parse_inline_subscript_comparison(
        self, expr_str: str, loop_var: str, loop: LoopRegion
    ) -> tuple[CompareOp, tuple[str, symbolic.SymbolicType, symbolic.SymbolicType], str, str | None] | None:
        """Parse a comparison whose gather is an INLINE array subscript: ``[f](array[b + c*i]) OP carrier``."""
        try:
            tree = ast.parse(expr_str, mode="eval").body
        except SyntaxError:
            return None
        if not (isinstance(tree, ast.Compare) and len(tree.ops) == 1 and len(tree.comparators) == 1):
            return None
        op_cls = type(tree.ops[0])
        if op_cls not in GUARDED_FOLDS:
            return None
        carrier = self._extract_name(tree.comparators[0])
        if carrier is None:
            return None
        left, transform = tree.left, None
        if (
            isinstance(left, ast.Call)
            and isinstance(left.func, ast.Name)
            and left.func.id in self.SUPPORTED_TRANSFORMS
            and len(left.args) == 1
            and not left.keywords
        ):
            transform, left = left.func.id, left.args[0]
        if not (isinstance(left, ast.Subscript) and isinstance(left.value, ast.Name)):
            return None
        array = left.value.id
        idx = left.slice
        if isinstance(idx, (ast.Tuple, ast.Slice, ast.List)):
            return None
        idx_str = ast.unparse(idx)
        aff = self._affine_index_in_loop_var(idx_str, loop_var, loop)
        if aff is None:
            return None
        base, coeff = aff
        return op_cls, (array, base, coeff), carrier, transform

    def _resolve_tmp_iedge(
        self, loop: LoopRegion, cond_block: ConditionalBlock, tmp_sym: str
    ) -> tuple[CompareOp | None, str | None, str | None, str | None]:
        """Find an in-edge binding ``tmp_sym`` to a comparison on the target loop."""
        for ie in loop.in_edges(cond_block):
            assigns = ie.data.assignments or {}
            rhs = assigns.get(tmp_sym)
            if rhs is None:
                continue
            try:
                tree = ast.parse(str(rhs), mode="eval").body
            except SyntaxError:
                continue
            res = self._parse_compare_node(tree)
            if res[0] is not None:
                return res
        return None, None, None, None

    def _parse_comparison(self, expr_str: str) -> tuple[CompareOp | None, str | None, str | None, str | None]:
        """Parse a comparison ``[f](g) OP c`` inlined directly in the condition."""
        try:
            tree = ast.parse(expr_str, mode="eval").body
        except SyntaxError:
            return None, None, None, None
        return self._parse_compare_node(tree)

    def _resolve_gather_iedge(
        self, loop: LoopRegion, gather_sym: str, loop_var: str, sdfg: SDFG
    ) -> tuple[str, Any, Any] | None:
        """Find an interstate binding ``gather_sym = arr[b + c*i]`` with an affine index."""
        for e in loop.all_interstate_edges():
            assigns = e.data.assignments or {}
            rhs = assigns.get(gather_sym)
            if rhs is None:
                continue
            try:
                tree = ast.parse(str(rhs), mode="eval").body
            except SyntaxError:
                continue
            if not isinstance(tree, ast.Subscript):
                continue
            if not isinstance(tree.value, ast.Name):
                continue
            arr = tree.value.id
            if arr not in sdfg.arrays:
                continue
            idx = tree.slice
            # Only a single 1-D affine index is supported.
            if isinstance(idx, (ast.Tuple, ast.Slice, ast.List)):
                continue
            idx_str = ast.unparse(idx)
            aff = self._affine_index_in_loop_var(idx_str, loop_var, loop)
            if aff is None:
                continue
            base, coeff = aff
            return arr, base, coeff
        return None

    @staticmethod
    def _affine_index_in_loop_var(
        idx_str: str, loop_var: str, loop: LoopRegion
    ) -> tuple[symbolic.SymbolicType, symbolic.SymbolicType] | None:
        """Decompose a gather index ``idx_str`` as ``base + coeff*loop_var``."""
        idx = symbolic.pystr_to_symbolic(idx_str)
        if symbolic.free_symbol_like(idx, symbolic.pystr_to_symbolic(loop_var)) is None:
            return None
        split = symbolic.affine_coefficients(idx, loop_var)
        if split is None:
            return None
        coeff, base = split
        # Base/coeff symbols must be loop-invariant, not assigned on body edges.
        body_assigned: OrderedSet[str] = OrderedSet()
        for e in loop.all_interstate_edges():
            body_assigned.update((e.data.assignments or {}).keys())
        for s in OrderedSet([*coeff.free_symbols, *base.free_symbols]):
            if str(s) in body_assigned:
                return None
        return base, coeff

    def _extract_name(self, node: ast.AST) -> str | None:
        if isinstance(node, ast.Name):
            return node.id
        return None

    #: Recognised unary gather transforms ``f(g)`` -> the Python builtin name.
    SUPPORTED_TRANSFORMS: ClassVar[OrderedSet[str]] = OrderedSet(["abs"])

    def _extract_transform(self, node: ast.AST) -> tuple[str | None, str | None]:
        """Return ``(transform, name)`` for a possibly-transformed operand."""
        if isinstance(node, ast.Name):
            return None, node.id
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in self.SUPPORTED_TRANSFORMS
            and len(node.args) == 1
            and not node.keywords
        ):
            inner = self._extract_name(node.args[0])
            if inner is not None:
                return node.func.id, inner
        return None, None

    def _extract_singleton_state(self, branch: ControlFlowBlock) -> SDFGState | None:
        if not isinstance(branch, ControlFlowRegion) or not all(isinstance(n, SDFGState) for n in branch.nodes()):
            return None
        content_states = [n for n in branch.nodes() if n.number_of_nodes() > 0]
        if len(content_states) != 1:
            return None
        return content_states[0]

    def _true_state_writes_carrier_from_array(
        self, state: SDFGState, loop: LoopRegion, carrier: str, array: str, gather_base: Any, gather_coeff: Any
    ) -> bool:
        """Verify the true state writes ``carrier = arr[base + coeff*i]`` through one terminal AccessNode."""
        # Require one write AccessNode for the carrier.
        carrier_writes = [n for n in state.data_nodes() if n.data == carrier and is_written(state, n)]
        if len(carrier_writes) != 1:
            return False
        carrier_an = carrier_writes[0]
        # The true branch must have exactly one terminal AccessNode: the carrier.
        terminal_outs = [n for n in state.data_nodes() if state.in_degree(n) > 0 and state.out_degree(n) == 0]
        if len(terminal_outs) != 1 or terminal_outs[0] is not carrier_an:
            return False
        source_an = self._walk_back_to_source(state, carrier_an)
        if source_an is None or source_an.data != array:
            return False
        # The source memlet must gather the compared single element.
        out_edges = list(state.out_edges(source_an))
        if not out_edges:
            return False
        loop_var = loop.loop_variable
        for oe in out_edges:
            if oe.data is None or oe.data.subset is None:
                continue
            ranges = as_range(oe.data.subset).ranges
            if len(ranges) != 1:
                continue
            lo, hi, step = ranges[0]
            if symbolic.simplify(as_expr(hi) - as_expr(lo)) != 0 or symbolic.simplify(step) != 1:
                continue  # not a single element
            aff = self._affine_index_in_loop_var(str(lo), loop_var, loop)
            if aff is None:
                continue
            base, coeff = aff
            if symbolic.simplify(base - gather_base) == 0 and symbolic.simplify(coeff - gather_coeff) == 0:
                return True
        return False

    def _walk_back_to_source(self, state: SDFGState, carrier_an: nodes.AccessNode) -> nodes.AccessNode | None:
        """Walk back through transients and identity tasklets to the source AccessNode."""
        cur = carrier_an
        while True:
            ins = list(state.in_edges(cur))
            if len(ins) != 1:
                return None
            upstream = ins[0].src
            if isinstance(upstream, nodes.Tasklet):
                t_ins = list(state.in_edges(upstream))
                if len(t_ins) != 1 or not AugAssignToWCR.is_copy(upstream, ins[0].src_conn, t_ins[0].dst_conn):
                    return None
                upstream = t_ins[0].src
                if not isinstance(upstream, nodes.AccessNode):
                    return None
            elif not isinstance(upstream, nodes.AccessNode):
                return None
            # An AccessNode with no in-edges is the source.
            if state.in_degree(upstream) == 0:
                return upstream
            cur = upstream

    def _classify_carrier(self, name: str, sdfg: SDFG) -> tuple[str | None, subsets.Range | None]:
        desc = sdfg.arrays.get(name)
        if desc is not None:
            if isinstance(desc, data.Scalar):
                return "scalar", subsets.Range([(0, 0, 1)])
            if isinstance(desc, data.Array) and tuple(desc.shape) == (1,):
                return "length_one_array", subsets.Range([(0, 0, 1)])
            return None, None
        # Symbol carrier: in ``sdfg.symbols`` but not ``sdfg.arrays``.
        if name in sdfg.symbols:
            return "symbol", None
        return None, None

    def _rhs_is_value_write(
        self,
        rhs_str: str,
        gather_sym: str | None,
        array: str,
        loop_var: str,
        loop: LoopRegion,
        gather_base: symbolic.SymbolicType,
        gather_coeff: symbolic.SymbolicType,
        transform: str | None,
    ) -> bool:
        """Whether ``rhs`` is the transformed value write from the same affine gather element."""
        try:
            tree: ast.AST = ast.parse(rhs_str, mode="eval").body
        except SyntaxError:
            return False
        tree = strip_identity(tree)
        if transform is not None:
            if not (
                isinstance(tree, ast.Call)
                and isinstance(tree.func, ast.Name)
                and tree.func.id == transform
                and len(tree.args) == 1
                and not tree.keywords
            ):
                return False
            tree = tree.args[0]
        elif isinstance(tree, ast.Call):
            return False  # unexpected transform refused
        if isinstance(tree, ast.Name):
            return tree.id == gather_sym
        if not (isinstance(tree, ast.Subscript) and isinstance(tree.value, ast.Name) and tree.value.id == array):
            return False
        idx = tree.slice
        if isinstance(idx, (ast.Tuple, ast.Slice, ast.List)):
            return False
        idx_str = ast.unparse(idx)
        aff = self._affine_index_in_loop_var(idx_str, loop_var, loop)
        if aff is None:
            return False
        base, coeff = aff
        return bool(symbolic.simplify(base - gather_base) == 0 and symbolic.simplify(coeff - gather_coeff) == 0)

    def _symbol_true_branch_writes_carrier(
        self,
        true_branch: ControlFlowBlock,
        loop: LoopRegion,
        carrier: str,
        array: str,
        gather_sym: str | None,
        gather_base: symbolic.SymbolicType,
        gather_coeff: symbolic.SymbolicType,
        transform: str | None = None,
        sdfg: SDFG | None = None,
    ) -> tuple[bool, str | None, Any]:
        """Verify symbol-carrier writes (value and optional index offset) and the index write of the true branch."""
        if not isinstance(true_branch, ControlFlowRegion):
            return False, None, 0
        loop_var = loop.loop_variable
        carrier_write_seen = False
        idx_carrier = None
        idx_offset: Any = 0
        for e in true_branch.edges():
            assigns = e.data.assignments or {}
            for lhs, rhs in assigns.items():
                rhs_str = str(rhs).strip()
                if lhs == carrier:
                    if not self._rhs_is_value_write(
                        rhs_str, gather_sym, array, loop_var, loop, gather_base, gather_coeff, transform
                    ):
                        return False, None, 0
                    carrier_write_seen = True
                elif idx_carrier is None and (offset := self.loop_var_offset(rhs_str, loop)) is not None:
                    # Index carrier is loop variable plus loop-invariant offset.
                    idx_carrier, idx_offset = lhs, offset
                else:
                    return False, None, 0  # unexpected extra write refused
        # True-branch states are empty, except one scalar index write ``idx = loop_var + offset``.
        for n in true_branch.nodes():
            if not isinstance(n, SDFGState):
                return False, None, 0  # nested control flow unsupported
            if len(n.nodes()) == 0:
                continue
            writes = scalar_assignments(n, required(sdfg))
            offset = None if writes is None or len(writes) != 1 else self.loop_var_offset(*writes.values(), loop)
            if idx_carrier is not None or offset is None:
                return False, None, 0  # node work is a side effect
            idx_carrier, idx_offset = next(iter(required(writes))), offset
        return carrier_write_seen, idx_carrier, idx_offset

    @staticmethod
    def loop_var_offset(rhs: str, loop: LoopRegion) -> Any | None:
        """``c`` when ``rhs`` is ``loop_var + c`` with ``c`` free of every symbol the loop sets, else ``None``."""
        try:
            expr = symbolic.pystr_to_symbolic(rhs)
        except (TypeError, ValueError, SyntaxError):
            return None
        # Relational flags are not index offsets.
        if not isinstance(expr, sympy.Expr):
            return None
        var = symbolic.pystr_to_symbolic(loop.loop_variable)
        offset = symbolic.simplify(expr - var)
        assigned = {k for e in loop.all_interstate_edges(recursive=True) for k in e.data.assignments} | {
            loop.loop_variable
        }
        if any(str(sym) in assigned for sym in offset.free_symbols):
            return None
        return offset

    def _collect_preloop_assignments(self, loop: LoopRegion, sdfg: SDFG) -> dict[str, str]:
        """Collect live assignments on the linear pre-loop chain, respecting shadows and staged RHS values."""
        preloop: dict[str, str] = {}
        parent = loop.parent_graph
        cur: ControlFlowBlock = loop
        seen: OrderedSet[Any] = OrderedSet()
        overwritten: set[str] = set()  # overwritten before loop: binding not live
        while True:
            ins = parent.in_edges(cur)
            if len(ins) != 1:
                break
            e = ins[0]
            for lhs, rhs in (e.data.assignments or {}).items():
                if (
                    lhs not in preloop
                    and lhs not in overwritten
                    and overwritten.isdisjoint(re.findall(r"\w+", str(rhs)))
                ):
                    staged = staged_iedge_rhs(str(rhs), e.src, sdfg)
                    preloop[lhs] = str(rhs) if staged is None else symbolic.symstr(staged)
            overwritten.update(e.data.assignments or {})  # nearer writes shadow farther bindings
            if e.src in seen or not isinstance(e.src, (SDFGState, ControlFlowRegion)):
                break
            seen.add(e.src)
            if isinstance(e.src, SDFGState):
                for array, rhs in (state_scalar_writes(e.src, sdfg) or {}).items():
                    live = array not in overwritten and overwritten.isdisjoint(re.findall(r"\w+", rhs))
                    if array not in preloop and live:
                        preloop[array] = rhs  # a scalar written by a pure state binds like an assignment
            overwritten.update(e.src.read_and_write_sets()[1])
            if isinstance(e.src, ControlFlowRegion):
                overwritten.update(k for edge in e.src.all_interstate_edges() for k in edge.data.assignments)
            cur = e.src
        return preloop

    @staticmethod
    def _seed_position_negative(position: Any) -> bool | None:
        """Is the seed's gathered array position negative?"""
        try:
            return bool(symbolic.simplify(position) < 0)
        except TypeError:
            return None

    def _verify_affine_seed(
        self,
        loop: LoopRegion,
        sdfg: SDFG,
        value_carrier: str,
        idx_carrier: str | None,
        array: str,
        base: Any,
        coeff: Any,
        start: Any,
        transform: str | None,
        idx_offset: Any = 0,
    ) -> bool:
        """Verify pre-loop value/index seeds match the first gathered element, with negative-position fallback."""
        preloop = self._collect_preloop_assignments(loop, sdfg)
        if value_carrier not in preloop:
            return False
        if idx_carrier is not None and idx_carrier not in preloop:
            return False

        # Pure-symbol pre-loop bindings; skip carriers and array reads.
        subs = {}
        for lhs, rhs in preloop.items():
            if lhs == value_carrier or lhs == idx_carrier:
                continue
            expr = parse_or_none.parse_or_none(rhs)
            if expr is None:
                continue
            if any(str(s) in sdfg.arrays for s in expr.free_symbols):
                continue  # skip array-read binding
            subs[symbolic.pystr_to_symbolic(lhs)] = expr

        def _resolve(expr: object) -> symbolic.SymbolicType | None:
            parsed = parse_or_none.parse_or_none(str(expr))
            return None if parsed is None else symbolic.simplify(parsed.subs(subs))

        seed_pos = _resolve(base + coeff * (start - 1))
        seed_idx = _resolve(start - 1 + idx_offset)
        if seed_pos is None or seed_idx is None:
            return False
        # Rewrites choose the slice lower bound from the seed position sign; refuse if undecidable.
        negative = self._seed_position_negative(seed_pos)
        if negative is None:
            return False
        # Negative seed positions fall back to ``start`` (``x = a[0]`` before ``range(N)``).
        if negative:
            seed_pos, seed_idx = _resolve(base + coeff * start), _resolve(start + idx_offset)
            if seed_pos is None or seed_idx is None:
                return False

        # Value seed must be the transformed gather at the seeded position.
        q = self._seed_gather_position(preloop[value_carrier], array, transform, preloop)
        if q is None:
            return False
        q_resolved = _resolve(q)
        if q_resolved is None or symbolic.simplify(q_resolved - seed_pos) != 0:
            return False
        if idx_carrier is None:
            return True
        # Index seed must match the seeded iteration plus offset.
        idx_resolved = _resolve(preloop[idx_carrier])
        if idx_resolved is None or symbolic.simplify(idx_resolved - seed_idx) != 0:
            return False
        return True

    def _seed_gather_position(
        self, rhs_str: str, array: str, transform: str | None, preloop: dict[str, str]
    ) -> str | None:
        """Extract the gather index from a value seed, following bound names and an optional transform."""
        # Follow renamed copies of the seed value.
        tree = bound_expression(rhs_str, preloop)
        if transform is not None:
            if not (
                isinstance(tree, ast.Call)
                and isinstance(tree.func, ast.Name)
                and tree.func.id == transform
                and len(tree.args) == 1
                and not tree.keywords
            ):
                return None
            tree = tree.args[0]
        elif isinstance(tree, ast.Call):
            return None
        # Follow gather-symbol indirection.
        if isinstance(tree, ast.Name):
            tree = bound_expression(tree.id, preloop)
        if not (isinstance(tree, ast.Subscript) and isinstance(tree.value, ast.Name) and tree.value.id == array):
            return None
        idx = tree.slice
        return ast.unparse(idx)

    def _seed_iteration(self, m: _Match, start: Any) -> Any:
        """The iteration the pre-loop seed stands at."""
        iter_lo = symbolic.simplify(start - 1)
        if self._seed_position_negative(m.gather_base + m.gather_coeff * iter_lo):
            return symbolic.simplify(start)
        return iter_lo

    def _gather_range(self, m: _Match, iter_lo: Any, iter_hi: Any) -> tuple[Any, Any]:
        """Inclusive array-position bounds of the affine gather over an iteration interval."""
        return (
            symbolic.simplify(m.gather_base + m.gather_coeff * iter_lo),
            symbolic.simplify(m.gather_base + m.gather_coeff * iter_hi),
        )

    def _rewrite(self, m: _Match, sdfg: SDFG) -> None:
        """Dispatch to value, transform or index ArgReduce rewriting and replace the loop."""
        if m.idx_carrier_name is not None:
            return self._rewrite_with_index(m, sdfg)
        if m.transform is not None:
            return self._rewrite_with_transform(m, sdfg)
        start = symbolic.simplify(m.iter_start)
        end = symbolic.simplify(m.iter_end)

        # Allocate output container for the carrier kind.
        if m.carrier_kind == "symbol":
            # Symbol carrier uses transient Reduce output rebound by edge.
            output_dtype = sdfg.symbols[m.carrier_name]
            out_name, _ = sdfg.add_scalar(
                f"_arg_max_buf_{m.loop.label}", output_dtype, transient=True, find_new_name=True
            )
            output_subset = subsets.Range([(0, 0, 1)])
        else:
            out_name = m.carrier_name
            output_subset = required(m.carrier_subset)

        # Reduce state replaces the loop.
        reduce_state = m.parent.add_state(m.loop.label + "_argmax")
        entry = reduce_state
        if m.keeps_seed:
            entry = m.parent.add_state(m.loop.label + "_argmax_seed")
            m.parent.add_edge(entry, reduce_state, dace.InterstateEdge())
            if m.carrier_kind == "symbol":
                seed = entry.add_tasklet("seed", {}, {"_out": None}, f"_out = {m.carrier_name}")
                entry.add_edge(
                    seed,
                    "_out",
                    entry.add_write(out_name),
                    None,
                    mm.Memlet(data=out_name, subset=copy.deepcopy(output_subset)),
                )
            else:
                seed = entry.add_tasklet("seed", {"_in": None}, {"_out": None}, "_out = _in")
                memlet = mm.Memlet(data=out_name, subset=copy.deepcopy(output_subset))
                entry.add_edge(entry.add_read(out_name), None, seed, "_in", copy.deepcopy(memlet))
                entry.add_edge(seed, "_out", entry.add_write(out_name), None, memlet)
        # Rebind symbol carriers after reduce; drop their pre-loop bind unless keeping the seed.
        symbol_carrier = m.carrier_kind == "symbol"
        replace_loop(
            m.parent,
            m.loop,
            entry,
            reduce_state,
            drop=(m.carrier_name,) if symbol_carrier and not m.keeps_seed else (),
            bind={m.carrier_name: out_name} if symbol_carrier else None,
        )

        read = reduce_state.add_read(m.input_array)
        write = reduce_state.add_write(out_name)

        # ``identity=None`` folds the pre-loop init already on the same AccessNode into the WCR.
        if symbol_carrier and not m.keeps_seed:
            identity = neutral_extreme(sdfg.arrays[m.input_array].dtype.type, m.op)
        else:
            identity = None
        node = Reduce(name=f"{m.loop.label}_argmax_reduce", wcr=extreme_wcr(m.op), axes=[0], identity=identity)
        node.add_in_connector("_in")
        node.add_out_connector("_out")
        reduce_state.add_node(node)
        # Slice in array-position space handles shifted gathers.
        iter_lo = self._seed_iteration(m, start) if symbol_carrier and not m.keeps_seed else start
        pos_lo, pos_hi = self._gather_range(m, iter_lo, end)
        input_memlet = mm.Memlet(data=m.input_array, subset=subsets.Range([(pos_lo, pos_hi, m.stride)]))
        reduce_state.add_edge(read, None, node, "_in", input_memlet)
        output_memlet = mm.Memlet(data=out_name, subset=output_subset)
        reduce_state.add_edge(node, "_out", write, None, output_memlet)

    def _rewrite_with_index(self, m: _Match, sdfg: SDFG) -> None:
        """Replace arg-reduction-with-index by one two-output ArgReduce over the strided slice."""
        end = symbolic.simplify(m.iter_end)
        # Include the seed iteration at ``start-1``.
        iter_lo = self._seed_iteration(m, symbolic.simplify(m.iter_start))
        n_elems = symbolic.simplify(end - iter_lo + 1)
        pos_lo, pos_hi = self._gather_range(m, iter_lo, end)

        arr_dtype = sdfg.arrays[m.input_array].dtype
        symbol_carrier = m.carrier_kind == "symbol"
        if symbol_carrier:
            val_buf, _ = sdfg.add_scalar(f"_argmax_val_{m.loop.label}", arr_dtype, transient=True, find_new_name=True)
            val_out = val_buf
            val_subset = subsets.Range([(0, 0, 1)])
        else:
            val_out = m.carrier_name
            val_subset = required(m.carrier_subset)
        idx_buf, _ = sdfg.add_scalar(f"_argmax_idx_{m.loop.label}", dtypes.int64, transient=True, find_new_name=True)
        argmax_state = m.parent.add_state(m.loop.label + "_argreduce")

        # ArgReduce subsumes both pre-loop binds; the bind state rebinds them.
        index_lo = symbolic.simplify(iter_lo + m.idx_offset)
        idx_carrier = required(m.idx_carrier_name)
        shifted = (lambda ref: ref) if index_lo == 0 else (lambda ref: f"({symbolic.symstr(index_lo)} + {ref})")
        # A scalar index carrier is written by a tasklet in the reduce state, a symbol one is rebound.
        index_is_array = idx_carrier in sdfg.arrays
        drop = []
        bind = {}
        if symbol_carrier:
            drop.append(m.carrier_name)
            bind[m.carrier_name] = val_out
        if not index_is_array:
            drop.append(idx_carrier)
            bind[idx_carrier] = shifted(idx_buf)
        replace_loop(m.parent, m.loop, argmax_state, argmax_state, drop=tuple(drop), bind=bind or None)

        node = ArgReduce(
            name=f"{m.loop.label}_argreduce",
            op=m.op.name.lower(),
            transform=m.transform or "",
            tie="last" if m.last_wins else "first",
        )
        argmax_state.add_node(node)
        # State volume explicitly so symbolic strides stay resolved.
        in_memlet = mm.Memlet(
            data=m.input_array, subset=subsets.Range([(pos_lo, pos_hi, m.gather_coeff)]), volume=n_elems
        )
        argmax_state.add_edge(argmax_state.add_read(m.input_array), None, node, "_in", in_memlet)
        for conn, out_name, out_subset, is_index in (
            ("_out_val", val_out, val_subset, False),
            ("_out_idx", idx_buf, subsets.Range([(0, 0, 1)]), True),
        ):
            out_memlet = mm.Memlet(data=out_name, subset=copy.deepcopy(out_subset))
            write = argmax_state.add_write(out_name)
            argmax_state.add_edge(node, conn, write, None, out_memlet)
            if is_index and index_is_array:
                write_index_arrays(argmax_state, write, {idx_carrier: shifted("__idx")})

    def _rewrite_with_transform(self, m: _Match, sdfg: SDFG) -> None:
        """Materialize a transformed contiguous buffer, then Reduce over it."""
        start = symbolic.simplify(m.iter_start)
        end = symbolic.simplify(m.iter_end)
        arr_dtype = sdfg.arrays[m.input_array].dtype

        # Buffer spans the slice including the seed.
        slice_lo = self._seed_iteration(m, start)
        n_elems = symbolic.simplify(end + 1 - slice_lo)

        buf, _ = sdfg.add_array(f"_argf_buf_{m.loop.label}", [n_elems], arr_dtype, transient=True, find_new_name=True)

        # Materialize ``buf[_j] = f(input_array[slice_lo + _j])``.
        mat_state = m.parent.add_state(m.loop.label + "_argf")
        gather = self._gather_range(m, slice_lo, slice_lo)[0] + symbolic.symbol("_j")
        mat_state.add_mapped_tasklet(
            name="transform_gather",
            map_ranges={"_j": (0, n_elems - 1, 1)},
            inputs={"__in": mm.Memlet(data=m.input_array, subset=subsets.Range([(gather, gather, 1)]))},
            code=f"__out = {m.transform}(__in)",
            outputs={"__out": mm.Memlet(data=buf, subset="_j")},
            external_edges=True,
        )

        # Reduce over the contiguous buffer.
        symbol_carrier = m.carrier_kind == "symbol"
        if symbol_carrier:
            out_dtype = sdfg.symbols[m.carrier_name]
            out_name, _ = sdfg.add_scalar(f"_argf_val_{m.loop.label}", out_dtype, transient=True, find_new_name=True)
            output_subset = subsets.Range([(0, 0, 1)])
            drop = (m.carrier_name,)
            bind = {m.carrier_name: out_name}
        else:
            out_name = m.carrier_name
            output_subset = required(m.carrier_subset)
            drop = ()
            bind = None
        reduce_state = m.parent.add_state(m.loop.label + "_argf_reduce")
        m.parent.add_edge(mat_state, reduce_state, dace.InterstateEdge())
        # Reduce over buf subsumes the pre-loop carrier seed.
        replace_loop(m.parent, m.loop, mat_state, reduce_state, drop=drop, bind=bind)

        read = reduce_state.add_read(buf)
        write = reduce_state.add_write(out_name)
        identity = neutral_extreme(arr_dtype.type, m.op)
        node = Reduce(name=f"{m.loop.label}_argf_reduce", wcr=extreme_wcr(m.op), axes=[0], identity=identity)
        node.add_in_connector("_in")
        node.add_out_connector("_out")
        reduce_state.add_node(node)
        reduce_state.add_edge(
            read, None, node, "_in", mm.Memlet(data=buf, subset=subsets.Range([(0, symbolic.simplify(n_elems - 1), 1)]))
        )
        reduce_state.add_edge(node, "_out", write, None, mm.Memlet(data=out_name, subset=output_subset))

    def match_predicate_index(
        self, loop: LoopRegion, sdfg: SDFG, skeleton: LoopSkeleton | None = None
    ) -> MatchPredIndex | None:
        """Match ``for i: if pred(a[i]): j = i`` with invariant offset and loop-invariant seed."""
        skeleton = skeleton if skeleton is not None else self.guarded_loop_skeleton(loop, sdfg)
        if skeleton is None or symbolic.simplify(required(loop_analysis.get_loop_stride(loop))) != 1:
            return None
        start, end, cond_block, cond_codeblock, true_branch = skeleton

        written = self.true_branch_writes_index_only(true_branch, loop, sdfg)
        if written is None or self._classify_carrier(written[0], sdfg)[0] is None:
            return None
        idx_carrier, offset = written

        # ``loop.edges()`` is the pre-guard binding chain.
        bindings: dict[str, str] = {}
        for e in loop.edges():
            if not e.data.is_unconditional():
                return None
            for lhs, rhs in (e.data.assignments or {}).items():
                if lhs in bindings or lhs == idx_carrier or lhs == loop.loop_variable:
                    return None  # rebound in one iteration: order-dependent
                bindings[lhs] = str(rhs)
        prep = self.prep_scalar_bindings(loop, sdfg, cond_block)
        for name, text in prep.items():
            if name in bindings or name == idx_carrier or name == loop.loop_variable:
                return None
            bindings[name] = text

        guard_text = self.condition_expression(loop, cond_block, cond_codeblock)
        wired = self.wire_guard(guard_text, bindings, idx_carrier, loop, sdfg)
        if wired is None:
            return None
        guard_code, guard_inputs = wired

        seed = self.predicate_seed(loop, idx_carrier, bindings, start + offset, sdfg)
        if seed is None or any(str(sym) in bindings for sym in offset.free_symbols):
            return None
        return MatchPredIndex(
            loop=loop,
            parent=loop.parent_graph,
            idx_carrier=idx_carrier,
            seed=seed,
            guard_code=guard_code,
            guard_inputs=guard_inputs,
            iter_start=start,
            iter_end=end,
            offset=offset,
        )

    def true_branch_writes_index_only(
        self, true_branch: ControlFlowBlock, loop: LoopRegion, sdfg: SDFG | None = None
    ) -> tuple[str, Any] | None:
        """Return the sole index carrier write ``idx = loop_var + c`` when the branch has no other effects."""
        if not isinstance(true_branch, ControlFlowRegion):
            return None
        written = None
        for e in true_branch.edges():
            if not e.data.is_unconditional():
                return None
            for lhs, rhs in (e.data.assignments or {}).items():
                offset = self.loop_var_offset(str(rhs).strip(), loop)
                if written is not None or offset is None:
                    return None
                written = (lhs, offset)
        for n in true_branch.nodes():
            if not isinstance(n, SDFGState):
                return None  # nested control flow is refused
            if len(n.nodes()) == 0:
                continue
            if written is not None or sdfg is None:
                return None  # node work is a side effect
            writes = state_scalar_writes(n, sdfg)
            if writes is None or len(writes) != 1:
                return None
            name, rhs = next(iter(writes.items()))
            offset = self.loop_var_offset(rhs, loop)
            if offset is None:
                return None
            written = (name, offset)
        return written

    def wire_guard(
        self, guard_str: str, bindings: dict[str, str], idx_carrier: str, loop: LoopRegion, sdfg: SDFG
    ) -> tuple[str, list[tuple[str, mm.Memlet]]] | None:
        """Turn the branch guard into mask-tasklet code plus the data inputs it reads."""
        try:
            tree = ast.parse(guard_str, mode="eval").body
        except SyntaxError:
            return None
        # One round per binding suffices for an acyclic chain.
        for round_index in range(len(bindings) + 1):
            finder = astutils.ASTFindReplace(dict(bindings))
            tree = finder.visit(tree)
            if finder.replace_count == 0:
                break
        else:
            return None

        wiring = GuardReadWiring(sdfg, loop)
        tree = wiring.visit(tree)
        # A guard that reads the carrier (``and p < 0``) closes after its first hit: no last index
        if wiring.refused or any(memlet.data == idx_carrier for _, memlet in wiring.reads.values()):
            return None
        connectors = OrderedSet(conn for conn, memlet in wiring.reads.values())
        for node in ast.walk(tree):
            if not isinstance(node, ast.Name):
                continue
            if node.id in connectors or node.id == loop.loop_variable:
                continue
            if node.id == idx_carrier or node.id in bindings or node.id not in sdfg.symbols:
                return None
        code = ast.unparse(ast.fix_missing_locations(tree))
        return code, list(wiring.reads.values())

    def predicate_seed(
        self,
        loop: LoopRegion,
        idx_carrier: str,
        bindings: dict[str, str],
        start: Any,
        sdfg: SDFG | None = None,
    ) -> Any | None:
        """``idx_carrier``'s pre-loop value, iff loop-invariant and provably ``<= start``."""
        parent = loop.parent_graph
        cur: ControlFlowBlock = loop
        rhs: str | None = None
        walked: OrderedSet[Any] = OrderedSet()
        while rhs is None:
            ins = parent.in_edges(cur)
            if len(ins) != 1:
                return None
            edge = ins[0]
            rhs = (edge.data.assignments or {}).get(idx_carrier)
            if rhs is None and isinstance(edge.src, SDFGState) and sdfg is not None:
                writes = state_scalar_writes(edge.src, sdfg)
                if writes is not None and idx_carrier in writes:
                    rhs = writes[idx_carrier]
            if rhs is None:
                if not isinstance(edge.src, SDFGState) or edge.src in walked:
                    return None  # cycle has no single pre-loop value
                walked.add(edge.src)
                cur = edge.src
        seed = parse_or_none.parse_or_none(str(rhs))
        if seed is None:
            return None
        blocked = OrderedSet([loop.loop_variable, idx_carrier, *bindings])
        if any(str(s) in blocked for s in seed.free_symbols):
            return None
        try:
            if not bool(simplified(as_expr(seed) - as_expr(start)) <= 0):
                return None
        except TypeError:
            return None
        return seed

    def rewrite_predicate_index(self, m: MatchPredIndex, sdfg: SDFG) -> None:
        """Replace the loop with ``init(seed) -> Map(masked index, WCR max) -> bind``."""
        desc = sdfg.arrays.get(m.idx_carrier)
        idx_dtype = desc.dtype if desc is not None else sdfg.symbols[m.idx_carrier]
        priv, _ = sdfg.add_scalar(f"_pred_index_{m.loop.label}", idx_dtype, transient=True, find_new_name=True)
        seed_str = symbolic.symstr(m.seed)
        priv_subset = subsets.Range([(0, 0, 1)])

        init_state = m.parent.add_state(m.loop.label + "_predidx_init")
        seed_tasklet = init_state.add_tasklet("pred_index_seed", {}, dict.fromkeys(["__out"]), f"__out = {seed_str}")
        init_state.add_edge(
            seed_tasklet,
            "__out",
            init_state.add_write(priv),
            None,
            mm.Memlet(data=priv, subset=copy.deepcopy(priv_subset)),
        )

        # False mask returns the seed, so all-false ranges leave the scalar untouched.
        ivar = m.loop.loop_variable
        map_state = m.parent.add_state(m.loop.label + "_predidx")
        map_state.add_mapped_tasklet(
            name="pred_index",
            map_ranges={ivar: subsets.Range([(symbolic.simplify(m.iter_start), symbolic.simplify(m.iter_end), 1)])},
            inputs={conn: copy.deepcopy(memlet) for conn, memlet in m.guard_inputs},
            code=f"__out = (({ivar} + ({symbolic.symstr(m.offset)})) if ({m.guard_code}) else ({seed_str}))",
            outputs={"__out": with_wcr(mm.Memlet(data=priv, subset=copy.deepcopy(priv_subset)), "max")},
            external_edges=True,
        )

        m.parent.add_edge(init_state, map_state, dace.InterstateEdge())
        if m.idx_carrier in sdfg.arrays:
            bind_state = m.parent.add_state(m.loop.label + "_predidx_bind")
            bind_task = bind_state.add_tasklet("pred_index_bind", {"__in": None}, {"__out": None}, "__out = __in")
            bind_state.add_edge(
                bind_state.add_read(priv),
                None,
                bind_task,
                "__in",
                mm.Memlet(data=priv, subset=copy.deepcopy(priv_subset)),
            )
            bind_state.add_edge(
                bind_task,
                "__out",
                bind_state.add_write(m.idx_carrier),
                None,
                mm.Memlet(data=m.idx_carrier, subset=copy.deepcopy(priv_subset)),
            )
            m.parent.add_edge(map_state, bind_state, dace.InterstateEdge())
            replace_loop(m.parent, m.loop, init_state, bind_state)
        else:
            replace_loop(m.parent, m.loop, init_state, map_state, bind={m.idx_carrier: priv})

    def _unguarded_nest(self, loop: LoopRegion) -> list[LoopRegion] | None:
        """The perfect nest from ``loop``, each level reached by unconditional edges without assignments."""
        nest = [loop]
        while True:
            inner = self._single_child_region(nest[-1], LoopRegion)
            if inner is None:
                return nest
            if any(e.data.assignments or not e.data.is_unconditional() for e in nest[-1].edges()):
                return None
            nest.append(inner)

    @staticmethod
    def _guard_bindings(innermost: LoopRegion, names: list[str]) -> dict[str, str] | None:
        """The unconditional bindings of the innermost body, each name bound once and no loop variable among them."""
        bindings: dict[str, str] = {}
        for e in innermost.edges():
            if not e.data.is_unconditional():
                return None
            for lhs, rhs in (e.data.assignments or {}).items():
                if lhs in bindings or lhs in names:
                    return None
                bindings[lhs] = str(rhs)
        return bindings

    @staticmethod
    def keeps_loaded_values(staged: dict[str, str], sdfg: SDFG) -> bool:
        """Whether every staged scalar is transient and holds the element it loads without a conversion."""
        for name, text in staged.items():
            value = ast.parse(text, mode="eval").body
            head = value.value if isinstance(value, ast.Subscript) else value
            if not sdfg.arrays[name].transient:
                return False
            if isinstance(head, ast.Name) and head.id in sdfg.arrays:
                if sdfg.arrays[head.id].dtype != sdfg.arrays[name].dtype:
                    return False
        return True

    def _box_extents(self, nest: list[LoopRegion], varying: set[str]) -> list[tuple[Any, Any]] | None:
        """The ``(start, end)`` of each unit-stride loop of the nest, when no bound moves with the nest."""
        extents: list[tuple[Any, Any]] = []
        for reduced in nest:
            if reduced.inverted:
                return None  # inverted do-while runs even on an empty range
            start = loop_analysis.get_init_assignment(reduced)
            end = loop_analysis.get_loop_end(reduced)
            stride = loop_analysis.get_loop_stride(reduced)
            if start is None or end is None or stride is None or symbolic.simplify(stride) != 1:
                return None
            if self._names_in(start, end) & varying:
                return None
            extents.append((start, end))
        return extents

    def match_partial_reduction(self, loop: LoopRegion, sdfg: SDFG) -> PartialReduction | None:
        """``K`` names no reduced loop and every reduced loop moves exactly one dimension of ``I`` by itself, so the
        nest visits a box."""
        nest = self._unguarded_nest(loop)
        if nest is None:
            return None
        names = [n.loop_variable for n in nest]
        if not all(names) or len(set(names)) != len(names):
            return None
        skeleton = self.guarded_loop_skeleton(nest[-1], sdfg)
        if skeleton is None or symbolic.simplify(required(loop_analysis.get_loop_stride(nest[-1]))) != 1:
            return None
        _, _, cond_block, guard, true_branch = skeleton
        # Bindings in front of the guard: symbols on the edges, scalars in the states.
        bindings = self._guard_bindings(nest[-1], names)
        staged = self.prep_scalar_bindings(nest[-1], sdfg, cond_block)
        if bindings is None or not self.keeps_loaded_values(staged, sdfg):
            return None
        bindings.update(staged)
        varying = set(names) | set(bindings)
        extents = self._box_extents(nest, varying)
        if extents is None:
            return None

        written = self.partial_write(true_branch, sdfg)
        if written is None:
            return None
        carrier, carrier_subset, value, scratch = written
        if any(begin != end_ for begin, end_, _ in carrier_subset.ranges):
            return None
        if self._names_in(*(begin for begin, _, _ in carrier_subset.ranges)) & varying:
            return None

        tree = self.substituted_guard(guard.as_string.strip(), bindings)
        if tree is None:
            return None
        fold = self.partial_fold(tree, value, carrier, carrier_subset, sdfg)
        if fold is None:
            return None
        wcr, gather = fold
        source = gather.value.id  # type: ignore[attr-defined]  -- partial_fold returns a Name-valued subscript
        if source == carrier or source not in sdfg.arrays:
            return None
        if sdfg.arrays[source].dtype != sdfg.arrays[carrier].dtype:
            return None  # guard compares before store conversion; reduction would convert first
        if value is not None and not isinstance(value, bool) and not self.same_element(value, gather):
            return None  # branch stores a different element than it compared
        source_subset = self.visited_box(gather, names, extents, varying)
        if source_subset is None:
            return None
        if loop_analysis.read_outside(sdfg, nest[0], bindings.keys() - staged.keys(), scratch | staged.keys()):
            return None
        return PartialReduction(
            loops=nest,
            parent=loop.parent_graph,
            carrier=carrier,
            carrier_subset=carrier_subset,
            source=source,
            source_subset=source_subset,
            wcr=wcr,
            extents=extents,
        )

    @staticmethod
    def same_element(left: ast.expr, right: ast.expr) -> bool:
        """Whether two subscripts name the same element: one array, and every index equal (``symbolic.equal``)."""
        if not (isinstance(left, ast.Subscript) and isinstance(right, ast.Subscript)):
            return False
        if (
            not (isinstance(left.value, ast.Name) and isinstance(right.value, ast.Name))
            or left.value.id != right.value.id
        ):
            return False
        lidx = left.slice.elts if isinstance(left.slice, ast.Tuple) else [left.slice]
        ridx = right.slice.elts if isinstance(right.slice, ast.Tuple) else [right.slice]
        if len(lidx) != len(ridx):
            return False
        try:
            return all(
                symbolic.equal(
                    symbolic.pystr_to_symbolic(ast.unparse(a)),
                    symbolic.pystr_to_symbolic(ast.unparse(b)),
                    is_length=False,
                )
                is True
                for a, b in zip(lidx, ridx, strict=True)
            )
        except (TypeError, ValueError, SyntaxError):
            return False

    @staticmethod
    def _names_in(*expressions: Any) -> set[str]:
        """The free symbol names of ``expressions``."""
        out: set[str] = set()
        for expr in expressions:
            out |= {str(name) for name in symbolic.free_symbols_and_functions(expr)}
        return out

    def partial_write(
        self, true_branch: ControlFlowBlock, sdfg: SDFG
    ) -> tuple[str, subsets.Range, ast.expr | bool | None, set[str]] | None:
        """``(carrier, element, value, scratch)`` of the one write the true branch makes, or ``None``."""
        if not isinstance(true_branch, ControlFlowRegion):
            return None
        if any(not isinstance(n, SDFGState) for n in true_branch.nodes()):
            return None
        if any(e.data.assignments or not e.data.is_unconditional() for e in true_branch.edges()):
            return None
        state = self._extract_singleton_state(true_branch)
        if state is None:
            return None
        sinks = [n for n in state.sink_nodes() if isinstance(n, nodes.AccessNode)]
        if len(sinks) != 1 or len(state.sink_nodes()) != 1:
            return None
        sink = sinks[0]
        into = state.in_edges(sink)
        if len(into) != 1 or into[0].data.wcr is not None or into[0].data.is_empty():
            return None
        element = into[0].data.get_dst_subset(into[0], state)
        if not isinstance(element, subsets.Range):
            return None
        walked = self._copy_chain(state, sink, into[0].src, sdfg)
        if walked is None:
            return None
        chain, value, scratch = walked
        if len(chain) != len(state.nodes()):
            return None  # extra work beside the chain would be dropped
        return sink.data, element, value, scratch

    @staticmethod
    def _copy_chain(
        state: SDFGState, sink: nodes.AccessNode, node: nodes.Node, sdfg: SDFG
    ) -> tuple[list[nodes.Node], ast.expr | bool, set[str]] | None:
        """Walk back through identity tasklets/scratch to a constant tasklet or source element."""
        chain: list[nodes.Node] = [sink]
        scratch: set[str] = set()
        while True:
            chain.append(node)
            ins = state.in_edges(node)
            if isinstance(node, nodes.Tasklet):
                code = node.code.as_string.strip()
                if node.side_effects or node.code.language != dtypes.Language.Python or len(node.out_connectors) != 1:
                    return None
                out_conn = next(iter(node.out_connectors))
                if not ins:
                    constant = re.fullmatch(rf"{re.escape(out_conn)}\s*=\s*(True|False)", code)
                    if constant is None or len(chain) != 2:
                        return None
                    value: ast.expr | bool | None = constant.group(1) == "True"
                    break
                if len(ins) != 1 or code != f"{out_conn} = {ins[0].dst_conn}":
                    return None
            elif isinstance(node, nodes.AccessNode):
                if not ins:  # source AccessNode
                    out = state.out_edges(node)
                    if len(out) != 1:
                        return None
                    indices = out[0].data.get_src_subset(out[0], state)
                    if not isinstance(indices, subsets.Range) or any(b != e for b, e, _ in indices.ranges):
                        return None
                    index = ", ".join(symbolic.symstr(b) for b, _, _ in indices.ranges)
                    value = ast.parse(f"{node.data}[{index}]", mode="eval").body
                    break
                desc = node.desc(sdfg)
                if not desc.transient or desc.total_size != 1 or len(ins) != 1 or len(state.out_edges(node)) != 1:
                    return None
                scratch.add(node.data)
            else:
                return None
            if len(ins) != 1 or ins[0].data.wcr is not None:
                return None
            node = ins[0].src
        return chain, value, scratch

    def substituted_guard(self, guard: str, bindings: dict[str, str]) -> ast.expr | None:
        """Substitute one level of bound names into ``guard``, refusing recursive bindings or parse failure."""

        class Substitute(ast.NodeTransformer):
            def __init__(self) -> None:
                self.ok = True

            def visit_Name(self, node: ast.Name) -> ast.AST:
                if node.id not in bindings:
                    return node
                try:
                    bound = ast.parse(bindings[node.id], mode="eval").body
                except SyntaxError:
                    self.ok = False
                    return node
                if any(isinstance(n, ast.Name) and n.id in bindings for n in ast.walk(bound)):
                    self.ok = False
                return bound

        try:
            tree = ast.parse(guard, mode="eval").body
        except SyntaxError:
            return None
        substitute = Substitute()
        tree = substitute.visit(tree)
        return tree if substitute.ok else None

    @staticmethod
    def is_carrier_element(node: ast.expr, carrier: str, carrier_subset: subsets.Range, sdfg: SDFG) -> bool:
        """Whether ``node`` reads ``carrier[K]``, ``K`` the one element of ``carrier_subset``."""
        if isinstance(node, ast.Name):
            return node.id == carrier and sdfg.arrays[carrier].total_size == 1
        if not (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == carrier):
            return False
        idx = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        if len(idx) != len(carrier_subset.ranges):
            return False
        try:
            return all(
                symbolic.equal(symbolic.pystr_to_symbolic(ast.unparse(i)), bounds[0], is_length=False) is True
                for i, bounds in zip(idx, carrier_subset.ranges, strict=True)
            )
        except (TypeError, ValueError, SyntaxError):
            return False

    def carrier_guard(
        self, node: ast.expr, carrier: str, carrier_subset: subsets.Range, sdfg: SDFG
    ) -> GuardedUpdate | None:
        """``node`` as the guard ``gather OP carrier[K]`` of a guarded update, ``gather`` another array's element."""

        def is_carrier(candidate: ast.expr) -> bool:
            return self.is_carrier_element(candidate, carrier, carrier_subset, sdfg)

        def is_gather(candidate: ast.expr) -> bool:
            return (
                isinstance(candidate, ast.Subscript)
                and isinstance(candidate.value, ast.Name)
                and not is_carrier(candidate)
            )

        return guarded_update(node, is_gather, is_carrier)

    def partial_fold(
        self,
        tree: ast.expr,
        value: ast.expr | bool | None,
        carrier: str,
        carrier_subset: subsets.Range,
        sdfg: SDFG,
    ) -> tuple[str, ast.Subscript] | None:
        """Determine WCR combine and gather from the guard and branch value, including NaN-preserving folds."""

        def is_gather(node: ast.expr) -> bool:
            return isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and not is_carrier(node)

        def is_carrier(node: ast.expr) -> bool:
            return self.is_carrier_element(node, carrier, carrier_subset, sdfg)

        def compare(node: ast.expr) -> tuple[dtypes.ReductionType, bool, ast.Subscript] | None:
            """``(op, strict, gather)`` of ``gather > carrier`` / ``carrier < gather`` / ... ."""
            found = self.carrier_guard(node, carrier, carrier_subset, sdfg)
            return None if found is None else (found.op, found.strict, found.value)

        if isinstance(value, bool):
            # Boolean ``any``/``all``: guard is the element or its negation.
            negated = isinstance(tree, ast.UnaryOp) and isinstance(tree.op, ast.Not)
            gather = tree.operand if negated else tree  # type: ignore[attr-defined]
            if not is_gather(gather) or negated == value:
                return None
            if sdfg.arrays[gather.value.id].dtype != dtypes.bool_ or sdfg.arrays[carrier].dtype != dtypes.bool_:
                return None
            return ("lambda a, b: a and b" if negated else "lambda a, b: a or b"), gather
        if value is None:
            return None
        integral = sdfg.arrays[carrier].dtype.type is not None and np.issubdtype(
            sdfg.arrays[carrier].dtype.type, np.integer
        )
        if isinstance(tree, ast.BoolOp) and isinstance(tree.op, ast.Or) and len(tree.values) == 2:
            # NaN-propagating guard in either operand order.
            for nan_test, comparison in (tree.values, tree.values[::-1]):
                parsed = compare(comparison)
                if not (
                    parsed is not None
                    and isinstance(nan_test, ast.Compare)
                    and len(nan_test.ops) == 1
                    and isinstance(nan_test.ops[0], ast.NotEq)
                    and self.same_element(nan_test.left, parsed[2])
                    and self.same_element(nan_test.comparators[0], parsed[2])
                ):
                    continue
                reduction, strict, gather = parsed
                if not strict and not integral:
                    return None
                return NAN_PROPAGATING_WCR[reduction], gather
            return None
        parsed = compare(tree)
        if parsed is None:
            return None
        reduction, strict, gather = parsed
        if not strict and not integral:
            return None
        return STRICT_WCR[reduction], gather

    def visited_box(
        self, gather: ast.Subscript, names: list[str], extents: list[tuple[Any, Any]], varying: set[str]
    ) -> subsets.Range | None:
        """Box of source elements visited by an affine gather over the nest."""
        idx = gather.slice.elts if isinstance(gather.slice, ast.Tuple) else [gather.slice]
        bounds = dict(zip(names, extents, strict=True))
        ranges = []
        moved: set[str] = set()
        for index in idx:
            if isinstance(index, ast.Slice):
                return None
            text = ast.unparse(index)
            try:
                expr = symbolic.pystr_to_symbolic(text)
            except (TypeError, ValueError, SyntaxError):
                return None
            used = self._names_in(expr) & varying
            if not used:
                ranges.append((expr, expr, 1))
                continue
            if len(used) != 1 or not used <= set(names) or used & moved:
                return None
            var = used.pop()
            offset = symbolic.pystr_to_symbolic(f"({text}) - ({var})")
            if self._names_in(offset) & varying:
                return None
            start, end = bounds[var]
            ranges.append(
                (
                    symbolic.pystr_to_symbolic(f"({symbolic.symstr(start)}) + ({symbolic.symstr(offset)})"),
                    symbolic.pystr_to_symbolic(f"({symbolic.symstr(end)}) + ({symbolic.symstr(offset)})"),
                    1,
                )
            )
            moved.add(var)
        if moved != set(names):
            return None
        return subsets.Range(ranges)

    def rewrite_partial_reduction(self, m: PartialReduction, sdfg: SDFG) -> None:
        """Replace the nest with Reduce into the carrier, seeded by its existing value."""
        loop = m.loops[0]
        state = SDFGState(loop.label + "_reduce", sdfg=sdfg)
        nonempty = [
            f"(({symbolic.symstr(end)}) >= ({symbolic.symstr(start)}))"
            for start, end in m.extents
            if not (symbolic.issymbolic(end - start) is False and end - start >= 0)
        ]
        if nonempty:
            branch = ControlFlowRegion(loop.label + "_reduce_body", sdfg=sdfg)
            branch.add_node(state, is_start_block=True)
            block: ControlFlowBlock = ConditionalBlock(loop.label + "_nonempty", sdfg=sdfg)
            block.add_branch(properties.CodeBlock(" and ".join(nonempty)), branch)
        else:
            block = state
        m.parent.add_node(block, is_start_block=m.parent.start_block is loop)
        replace_loop(m.parent, loop, block, block)

        node = Reduce(name=f"{loop.label}_reduce", wcr=m.wcr, axes=None, identity=None)
        node.add_in_connector("_in")
        node.add_out_connector("_out")
        state.add_node(node)
        state.add_edge(state.add_read(m.source), None, node, "_in", mm.Memlet(data=m.source, subset=m.source_subset))
        state.add_edge(
            node, "_out", state.add_write(m.carrier), None, mm.Memlet(data=m.carrier, subset=m.carrier_subset)
        )

    # Masked argmin/argmax into array elements.

    def match_masked_arg(self, loop: LoopRegion, sdfg: SDFG) -> MaskedArgReduction | None:
        """Match a guarded masked arg-reduction with an optional independent column loop."""
        column = self._single_child_region(loop, LoopRegion)
        if column is not None and (
            not column.loop_variable or any(e.data.assignments or not e.data.is_unconditional() for e in loop.edges())
        ):
            return None
        innermost = column if column is not None else loop
        skeleton = self.guarded_loop_skeleton(innermost, sdfg)
        if skeleton is None:
            return None
        guard, true_branch = skeleton[3], skeleton[4]
        nest = [loop] if column is None else [loop, column]
        names = [n.loop_variable for n in nest]
        if len(set(names)) != len(names):
            return None
        bindings = self._guard_bindings(innermost, names)
        if bindings is None:
            return None
        for name, text in self.prep_scalar_bindings(innermost, sdfg, skeleton[2]).items():
            if name in bindings:
                return None
            bindings[name] = text
        extents = self._box_extents(nest, set(names) | set(bindings))
        if extents is None:
            return None
        writes = self.arg_writes(true_branch, loop, sdfg, bindings)
        if writes is None:
            return None
        carrier, carrier_subset, value, scratch, index, index_subset, offset = writes
        writes = writes[:-1]
        varying = {loop.loop_variable, *bindings}
        for element in (carrier_subset, index_subset):
            if any(rng[0] != rng[1] for rng in element.ranges) or self._names_in(*element.min_element()) & varying:
                return None
            if column is not None and not self.moves_with(element, column.loop_variable, varying):
                return None
        tree = self.substituted_guard(guard.as_string.strip(), bindings)
        parsed = None if tree is None or carrier == index else self.masked_compare(tree, writes, sdfg)
        if parsed is None:
            return None
        op_ast, gather, seed = parsed
        source = gather.value.id  # type: ignore[attr-defined]  -- carrier_guard returns a Name-valued subscript
        if source not in sdfg.arrays or sdfg.arrays[source].dtype != sdfg.arrays[carrier].dtype:
            return None
        if not self.same_element(value, gather):
            return None  # branch stores a different element than it compared
        if loop_analysis.read_outside(sdfg, loop, set(bindings), scratch):
            return None
        wiring = GuardReadWiring(sdfg, loop)
        wired_guard = ast.unparse(wiring.visit(copy.deepcopy(tree)))
        wired_gather = ast.unparse(wiring.visit(copy.deepcopy(gather)))
        wired_seed = ast.unparse(wiring.visit(copy.deepcopy(seed)))
        if wiring.refused:
            return None
        return MaskedArgReduction(
            reduced=loop,
            column=column,
            carrier=carrier,
            carrier_subset=carrier_subset,
            index=index,
            index_subset=index_subset,
            guard=wired_guard,
            gather=gather,
            wired_gather=wired_gather,
            wired_seed=wired_seed,
            inputs=dict(wiring.reads.values()),
            op=GUARDED_FOLDS[op_ast],
            last_wins=self._resolve_last_wins(op_ast, True),
            start=extents[0][0],
            end=extents[0][1],
            offset=offset,
        )

    def masked_compare(
        self, tree: ast.expr, writes: tuple, sdfg: SDFG
    ) -> tuple[CompareOp, ast.Subscript, ast.expr] | None:
        """Extract the guard comparison and reject masks that read carrier, index or scratch."""
        carrier, carrier_subset, scratch, index = writes[0], writes[1], writes[3], writes[4]
        conjuncts = tree.values if isinstance(tree, ast.BoolOp) and isinstance(tree.op, ast.And) else [tree]
        guards = [(c, self.carrier_guard(c, carrier, carrier_subset, sdfg)) for c in conjuncts]
        guards = [(c, found) for c, found in guards if found is not None]
        if len(guards) != 1:
            return None
        compare, found = guards[0]
        read = {n.id for c in conjuncts if c is not compare for n in ast.walk(c) if isinstance(n, ast.Name)}
        read |= {n.id for n in ast.walk(found.value) if isinstance(n, ast.Name)}
        if read & {carrier, index, *scratch}:
            return None
        return found.compare, found.value, found.carry

    @staticmethod
    def bound(expr: str, bindings: dict[str, str]) -> str:
        """``expr`` with every name ``bindings`` binds replaced by its expression, or ``expr`` when it does not parse."""
        try:
            parsed = symbolic.pystr_to_symbolic(expr)
        except (TypeError, ValueError, SyntaxError):
            return expr
        if not isinstance(parsed, sympy.Basic):
            return expr
        names = {str(sym): sym for sym in parsed.free_symbols}
        return symbolic.symstr(
            parsed.subs({names[k]: symbolic.pystr_to_symbolic(v) for k, v in bindings.items() if k in names})
        )

    def moves_with(self, element: subsets.Range, var: str, blocked: set[str]) -> bool:
        """Whether one dimension of ``element`` is ``var + c``, ``c`` free of ``var`` and ``blocked``."""
        for begin in element.min_element():
            offset = symbolic.pystr_to_symbolic(f"({symbolic.symstr(begin)}) - ({var})")
            if var in self._names_in(begin) and not self._names_in(offset) & (blocked | {var}):
                return True
        return False

    def arg_writes(
        self, true_branch: ControlFlowBlock, loop: LoopRegion, sdfg: SDFG, bindings: dict[str, str]
    ) -> tuple[str, subsets.Range, ast.expr, set[str], str, subsets.Range, Any] | None:
        """Parse the branch's sole index and value writes into carrier/source/index metadata."""
        if any(e.data.assignments or not e.data.is_unconditional() for e in true_branch.all_interstate_edges()):
            return None
        state = self._extract_singleton_state(true_branch)
        if state is None or len(state.sink_nodes()) != 2:
            return None
        value_write, index_write, covered = None, None, 0
        for sink in state.sink_nodes():
            into = state.in_edges(sink)
            if not isinstance(sink, nodes.AccessNode) or len(into) != 1 or into[0].data.wcr is not None:
                return None
            element = into[0].data.get_dst_subset(into[0], state)
            src = into[0].src
            if not isinstance(element, subsets.Range):
                return None
            stored = (
                re.fullmatch(rf"{re.escape(into[0].src_conn)}\s*=\s*(.+)", src.code.as_string.strip())
                if isinstance(src, nodes.Tasklet)
                else None
            )
            offset = None if stored is None else self.loop_var_offset(self.bound(stored.group(1), bindings), loop)
            if (
                offset is not None
                and src.code.language == dtypes.Language.Python
                and not src.side_effects
                and not state.in_edges(src)
                and state.out_degree(src) == 1
            ):
                index_write = (sink.data, element, offset)
                covered += 2
                continue
            walked = self._copy_chain(state, sink, src, sdfg)
            if walked is None or isinstance(walked[1], bool) or value_write is not None:
                return None
            chain, value, scratch = walked
            value_write = (sink.data, element, value, scratch)
            covered += len(chain)
        if value_write is None or index_write is None or covered != len(state.nodes()):
            return None
        return *value_write, *index_write

    def rewrite_masked_arg(self, m: MaskedArgReduction, sdfg: SDFG) -> None:
        """Rewrite masked arg-reduction via best-value, best-index and bind states."""
        loop, var = m.reduced, m.reduced.loop_variable
        parent = loop.parent_graph
        best = sdfg.add_scalar(
            f"_argbest_{loop.label}", sdfg.arrays[m.carrier].dtype, transient=True, find_new_name=True
        )[0]
        pick = sdfg.add_scalar(
            f"_argpick_{loop.label}", sdfg.arrays[m.index].dtype, transient=True, find_new_name=True
        )[0]
        sentinel = symbolic.symstr(m.start - 1 if m.last_wins else m.end + 1)
        point = subsets.Range([(0, 0, 1)])

        host = parent if m.column is None else m.column
        for block in list(host.nodes()) if m.column is not None else []:
            host.remove_node(block)
        init = host.add_state(
            f"{loop.label}_arg_init", is_start_block=m.column is not None or parent.start_block is loop
        )
        init.add_edge(
            init.add_read(m.carrier),
            None,
            init.add_write(best),
            None,
            mm.Memlet(data=m.carrier, subset=copy.deepcopy(m.carrier_subset), other_subset=copy.deepcopy(point)),
        )
        seed = init.add_tasklet("arg_pick_seed", {}, dict.fromkeys(["__out"]), f"__out = {sentinel}")
        init.add_edge(seed, "__out", init.add_write(pick), None, mm.Memlet(data=pick, subset=copy.deepcopy(point)))

        # Each map evaluates the guard dynamically with short-circuit reads.
        guard, gather = m.guard, m.wired_gather
        inputs = {conn: copy.deepcopy(memlet) for conn, memlet in m.inputs.items()}
        for memlet in inputs.values():
            memlet.dynamic = True
        ranges = {var: subsets.Range([(m.start, m.end, 1)])}
        fold = "min" if m.op == dtypes.ReductionType.Min else "max"
        value_state = host.add_state(f"{loop.label}_arg_value")
        value_state.add_mapped_tasklet(
            "arg_value",
            ranges,
            copy.deepcopy(inputs),
            f"__out = ({gather} if ({guard}) else {m.wired_seed})",
            {"__out": with_wcr(mm.Memlet(data=best, subset=copy.deepcopy(point)), fold)},
            external_edges=True,
        )
        index_state = host.add_state(f"{loop.label}_arg_index")
        index_state.add_mapped_tasklet(
            "arg_index",
            ranges,
            {**copy.deepcopy(inputs), "__best": mm.Memlet(data=best, subset=copy.deepcopy(point))},
            f"__out = ({var} if (({guard}) and {gather} == __best) else {sentinel})",
            {"__out": with_wcr(mm.Memlet(data=pick, subset=copy.deepcopy(point)), "max" if m.last_wins else "min")},
            external_edges=True,
        )

        source = m.gather.value.id  # type: ignore[attr-defined]
        kept = astutils.ASTFindReplace({var: "__pick"}).visit(copy.deepcopy(m.gather.slice))
        bind_state = host.add_state(f"{loop.label}_arg_bind")
        bind = bind_state.add_tasklet(
            "arg_bind",
            dict.fromkeys(["__pick", "__src"]),
            dict.fromkeys(["__index", "__value"]),
            f"if __pick != {sentinel}:\n    __index = __pick + ({symbolic.symstr(m.offset)})\n"
            f"    __value = __src[{ast.unparse(kept)}]",
        )
        bind_state.add_edge(
            bind_state.add_read(pick), None, bind, "__pick", mm.Memlet(data=pick, subset=copy.deepcopy(point))
        )
        src_memlet = mm.Memlet.from_array(source, sdfg.arrays[source])
        src_memlet.dynamic = True
        bind_state.add_edge(bind_state.add_read(source), None, bind, "__src", src_memlet)
        for conn, name, element in (("__index", m.index, m.index_subset), ("__value", m.carrier, m.carrier_subset)):
            bind_state.add_edge(
                bind,
                conn,
                bind_state.add_write(name),
                None,
                mm.Memlet(data=name, subset=copy.deepcopy(element), dynamic=True),
            )
        host.add_edge(init, value_state, dace.InterstateEdge())
        host.add_edge(value_state, index_state, dace.InterstateEdge())
        host.add_edge(index_state, bind_state, dace.InterstateEdge())

        # The column loop, if present, takes the reduced loop's place.
        first, last = (init, bind_state) if m.column is None else (m.column, m.column)
        if m.column is not None:
            parent.add_node(m.column, is_start_block=parent.start_block is loop)
            loop.remove_node(m.column)
        replace_loop(parent, loop, first, last)


__all__ = ["NAN_PROPAGATING_WCR"]
