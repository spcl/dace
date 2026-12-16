# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""One scan lift over a carried value: every loop prefix a later iteration reads becomes a scan.

A loop whose carried value is read inside the loop (each iteration needs the prefix) becomes ONE of: a `Scan` node
(associative operator, inclusive or exclusive), a `StateScan` node (finite or GF(2)-affine state), or a stream
compaction (mask, exclusive scan of the mask, guarded scatter). A counter `c = c + s(i)` is an exclusive scan of the
increments.
"""

import ast
import copy
from collections.abc import Sequence
from typing import Any, NamedTuple

import sympy
from ordered_set import OrderedSet

import dace
from dace import SDFG, data, dtypes, properties, subsets, symbolic
from dace import memlet as mm
from dace.libraries.standard.nodes.reduce import Reduce
from dace.libraries.standard.nodes.scan import (
    COEF2_CONNECTOR_NAME,
    COEF_CONNECTOR_NAME,
    DEN_CONNECTOR_NAME,
    INIT_CONNECTOR_NAME,
    INPUT_CONNECTOR_NAME,
    OUTPUT_CONNECTOR_NAME,
    Scan,
    ScanOp,
    in_connector,
    init_connector,
    out_connector,
)
from dace.libraries.standard.nodes.state_scan import INIT_CONNECTOR, OUT_CONNECTOR, StateScan, StateScanKind
from dace.memlet import Memlet
from dace.optionals import required
from dace.sdfg import nodes
from dace.sdfg.propagation import propagate_memlets_sdfg
from dace.sdfg.replace import replace_in_codeblock
from dace.sdfg.sdfg import InterstateEdge
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    BreakBlock,
    ConditionalBlock,
    ContinueBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    ReturnBlock,
    SDFGState,
    SymbolResolver,
    block_writes,
    is_written,
)
from dace.sdfg.utils import data_out_edges
from dace.symbolic import as_basic, as_expr
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.interstate.loop_to_map import LoopLift, Refusal
from dace.transformation.passes.analysis import canon_stats, loop_analysis, scopes
from dace.transformation.passes.analysis.loop_analysis import get_init_assignment, get_loop_end, get_loop_stride
from dace.transformation.passes.analysis.recurrence import (
    Leaf,
    carried_fold,
    carry_distance_kind,
    classify_subset,
    fold_identity,
    scan_update,
    split_recurrence,
    value_walk,
)
from dace.transformation.passes.buffer_expansion import BufferExpansion
from dace.transformation.passes.canonicalize.idiom_recognition.candidates import (
    candidate_loops,
    index_loops,
    plan_rows,
    selected_loop_candidates,
)
from dace.transformation.passes.canonicalize.idiom_recognition.carried import (
    Carried,
    ScanRow,
    all_convertible,
    classify_scan,
    convert_updates,
)
from dace.transformation.passes.canonicalize.idiom_recognition.find_first import linear_chain, names_in, written_data
from dace.transformation.passes.canonicalize.normalization.demote_non_structural_symbols import demote_symbol_to_scalar
from dace.transformation.passes.loop_specialization import specialize_loop_under_condition
from dace.transformation.passes.loop_to_reduce import only_read_modify_written
from dace.transformation.passes.parallelization.parallelize_loops import (
    loop_parallelizes,
    parallelize_loop,
    rescuing_buffers,
)
from dace.transformation.passes.scalar_fission import (
    AccessIndex,
    ScalarFission,
    rename_access,
    rename_into_nested_sdfgs,
)

#: Prefix for the per-iteration transient buffers the rewrite allocates.
#: Prefixes of the transients and symbols the lift introduces.
INCREMENT_PREFIX = "counter_increment_"
RANK_PREFIX = "counter_rank_"
COUNTER_TOTAL_PREFIX = "counter_total_"
COUNTER_BASE_PREFIX = "counter_base_"
STEP_PREFIX = "counter_step_"
MIN_PREFIX = "counter_min_"
#: Rounds of lifting, one per counter nested in a lifted loop
MAX_ROUNDS = 8

#: Prefixes for the transients and symbol this pass introduces.
MASK_PREFIX = "compaction_mask_"
IDX_PREFIX = "compaction_rank_"
TOTAL_PREFIX = "compaction_total_"
BASE_PREFIX = "compaction_base_"

#: Index dtype of the rank buffer, the total and the cursor base symbol. An index stays int64.
COUNT_DTYPE = dtypes.int64

#: The rank buffer and the total narrow to this when every cursor offset ``K * rank`` fits it: half the scan's write and
#: phase 3's read.
NARROW_COUNT_DTYPE = dtypes.int32
NARROW_COUNT_LIMIT = 2**31 - 1

_DELTA_BUF_PREFIX = "_scan_in_"
_COEF_BUF_PREFIX = "_scan_coef_"
_SCAN_BUF_PREFIX = "_scan_out_"
_SEED_SCALAR_PREFIX = "_scan_seed_"

#: Element type of the predicate mask of a single loop; a nest's mask counts the inner loop's taken iterations at the
#: rank's width.
MASK_DTYPE = dtypes.int8


class CounterMatch(NamedTuple):
    """A liftable counter loop: the counter, its step as Python text, and the edge that bumps it."""

    loop: LoopRegion
    counter: str
    step: str
    bump: InterstateEdge
    derived: frozenset[str]
    #: The bump sits on the one path through the body: every iteration stores its increment.
    every_iteration: bool
    #: The arrays the counter indexes, each iteration within its own segment ``[c, c + s)``.
    cursor_arrays: frozenset[str] = frozenset()
    #: Whether ``s >= 0`` is proven; else phase 3 runs in parallel under a check of the increments.
    nonnegative: bool = True
    #: The frontend's ``t = c + s; c = t``: the symbol the step is added into, on its own edge before the bump.
    temp: str | None = None
    #: The bump sits in a loop inside ``loop``: an iteration's increment is the sum of its bumps.
    nested: bool = False
    #: The transients the body computes for a test, a bound or a step: phase 1 keeps the dataflow that writes them.
    kept: frozenset[str] = frozenset()
    #: Several bump sites (TSVC s123): an iteration's increment is the sum of the bumps it runs, each its own step.
    multi: bool = False


class NestLevel(NamedTuple):
    """One unit-stride loop level of the matched compaction nest."""

    loop: LoopRegion
    start: symbolic.SymbolicType
    trip: symbolic.SymbolicType
    preamble: list[ControlFlowBlock]
    child: ControlFlowBlock
    tail: tuple[ControlFlowBlock, ...] = ()


class CompactionMatch(NamedTuple):
    """A matched conditional-append nest and everything the rewrite touches."""

    root: LoopRegion
    levels: tuple[NestLevel, ...]
    parent: AbstractControlFlowRegion
    sdfg: SDFG
    cond_block: ConditionalBlock
    cond_str: str
    cursor: str
    step: symbolic.SymbolicType
    accumulators: frozenset[str] = frozenset()


def step_of(counter: str, rhs: str) -> str | None:
    """``s`` of ``counter + s`` (:func:`~recurrence.carried_fold`) when ``s`` does not read ``counter``, as code."""
    fold = carried_fold(symbolic.pystr_to_symbolic(rhs), counter)
    if fold is None or fold[0] is not ScanOp.SUM:
        return None
    return symbolic.symstr(fold[1])


def writers(state: SDFGState, containers: set[str] | frozenset[str]) -> set[nodes.Node]:
    """The access nodes in ``state`` that write ``containers``, with every node upstream of them."""
    keep = {n for n in state.data_nodes() if n.data in containers and state.in_degree(n) > 0}
    stack = list(keep)
    while stack:
        for edge in state.in_edges(stack.pop()):
            if edge.src not in keep:
                keep.add(edge.src)
                stack.append(edge.src)
    return keep


def attached(region: ControlFlowRegion, sdfg: SDFG) -> bool:
    """Whether ``region`` still hangs off ``sdfg``: an earlier lift in the sweep may have detached it."""
    current = region
    while current is not sdfg:
        parent = current.parent_graph
        if parent is None or current not in parent.nodes():
            return False
        current = parent
    return True


from dace.sdfg.facts_analysis import FactsAnalysis
from dace.transformation.passes.analysis.carried_state import gf2_state
from dace.transformation.passes.analysis.finite_state import (
    StepSlice,
    assignments_in,
    carried_symbols,
    finite_state,
    names,
    step_sdfg,
    step_slices,
    straight_chain,
)


def is_reduction(loop: LoopRegion, symbol: str) -> bool:
    """Whether ``symbol``'s only assignment in ``loop`` is a sum or product fold ``symbol = symbol + e`` or
    ``symbol * e``, either way round, with ``e`` free of ``symbol`` (:func:`~recurrence.carried_fold`)."""
    rhs = [value for lhs, value in assignments_in(loop) if lhs == symbol]
    if len(rhs) != 1:
        return False
    fold = carried_fold(symbolic.pystr_to_symbolic(rhs[0]), symbol)
    return fold is not None and fold[0] in (ScanOp.SUM, ScanOp.PRODUCT)


def folds_only(loop: LoopRegion, symbol: str) -> bool:
    """Whether ``symbol`` is a sum or product reduction nothing else in ``loop`` reads: only its exit value is
    used, which is the loop's closed form, not a scan."""
    if not is_reduction(loop, symbol):
        return False
    if any(symbol in names(rhs) for lhs, rhs in assignments_in(loop) if lhs != symbol):
        return False
    return not any(symbol in state.free_symbols for state in loop.states())


def scan_node(loop: LoopRegion) -> tuple[StateScan, StepSlice] | None:
    """A :class:`StateScan` for ``loop``'s carried state, finite if it is, else GF(2)-affine, or ``None``. The structural
    conditions go first: the proofs ask z3."""
    chain = straight_chain(loop)
    if chain is None:
        return None
    carried = carried_symbols(loop, chain)
    reductions = {name for name in carried if is_reduction(loop, name)}
    steps = [
        step
        for step in step_slices(loop)
        if set(carried) - reductions <= {step.symbol} and not folds_only(loop, step.symbol)
    ]
    if not steps:
        return None
    finite = finite_state(loop, steps)
    if finite is not None:
        node = StateScan(f"{loop.label}_state_scan", tuple(sorted(finite.step.tables)))
        node.kind, node.base, node.count = StateScanKind.FINITE, finite.base, finite.count
        return node, finite.step
    affine = gf2_state(loop, steps)
    if affine is not None:
        node = StateScan(f"{loop.label}_state_scan", tuple(sorted(affine.step.tables)))
        node.kind, node.bits = StateScanKind.GF2_AFFINE, affine.bits
        return node, affine.step
    return None


def declared_dtypes(expr: Any, sdfg: SDFG) -> Any:
    """``expr`` with each free symbol whose dtype is not the one ``sdfg`` declares replaced by one that is: a loop bound
    re-parsed from its text can come back from SymPy's cache at another dtype (``N`` as ``int``, not ``int64``)."""
    expr = symbolic.pystr_to_symbolic(expr)
    if not isinstance(expr, sympy.Basic):
        return expr
    wrong = [sym for sym in expr.free_symbols if str(sym) in sdfg.symbols and sym.dtype != sdfg.symbols[str(sym)]]
    if not wrong:
        return expr
    # The instance an array shape holds keeps the declared assumptions too
    shapes = {
        str(sym): sym
        for desc in sdfg.arrays.values()
        for dim in desc.shape
        if isinstance(dim, sympy.Basic)
        for sym in dim.free_symbols
    }

    def declared(sym: sympy.Symbol) -> sympy.Symbol:
        """The symbol named ``sym`` at the dtype (and shape assumptions) ``sdfg`` declares."""
        dtype = sdfg.symbols[str(sym)]
        shaped = shapes.get(str(sym))
        return shaped if shaped is not None and shaped.dtype == dtype else symbolic.symbol(str(sym), dtype)

    # ``subs`` sees same-named symbols as equal and keeps the stale one; ``xreplace`` swaps the instance
    return expr.xreplace({sym: declared(sym) for sym in wrong})


def lift_state_scan(loop: LoopRegion, node: StateScan, found: StepSlice, target: str = "cpu") -> None:
    """Replace ``loop``'s carried state by ``node``, in a state in front of it."""
    sdfg = loop.sdfg
    for name in sorted(name for name in found.tables if name in sdfg.symbols):
        dtype = sdfg.symbols[name]
        demote_symbol_to_scalar(sdfg, name, dtype, in_scalar_name=name)
        sdfg.add_scalar(name, dtype, transient=False)
    parent: ControlFlowRegion = loop.parent_graph
    begin = loop_analysis.get_init_assignment(loop)
    end = loop_analysis.get_loop_end(loop) + 1
    dtype = sdfg.symbols.get(found.symbol, dtypes.int64)
    sequence = sdfg.add_array(f"{found.symbol}_states", [end - begin + 1], dtype, transient=True, find_new_name=True)[0]
    seed = sdfg.add_scalar(f"{found.symbol}_start", dtype, transient=True, find_new_name=True)[0]
    scan_state = parent.add_state_before(loop, f"{loop.label}_state_scan", is_start_block=parent.start_block is loop)
    node.step = step_sdfg(loop, found)
    node.state = found.symbol
    node.iterate = loop.loop_variable
    node.begin = declared_dtypes(begin, sdfg)
    node.end = declared_dtypes(end, sdfg)
    node.count = declared_dtypes(node.count, sdfg)
    scan_state.add_node(node)
    # the program may have an array named like the connector, which validation refuses
    conn = sdfg.find_new_symbol("out")
    take = scan_state.add_tasklet("start_state", {}, {conn: None}, f"{conn} = {found.symbol}")
    start = scan_state.add_access(seed)
    scan_state.add_edge(take, conn, start, None, Memlet(f"{seed}[0]"))
    scan_state.add_edge(start, None, node, INIT_CONNECTOR, Memlet(f"{seed}[0]"))
    for name in sorted(found.tables):
        scan_state.add_edge(scan_state.add_read(name), None, node, name, Memlet.from_array(name, sdfg.arrays[name]))
    scan_state.add_edge(
        node, OUT_CONNECTOR, scan_state.add_write(sequence), None, Memlet.from_array(sequence, sdfg.arrays[sequence])
    )
    first = symbolic.symstr(begin, cpp_mode=False)
    body_start = loop.start_block
    head = loop.add_state(f"{loop.label}_start_state", is_start_block=True)
    loop.add_edge(
        head,
        body_start,
        dace.InterstateEdge(assignments={found.symbol: f"{sequence}[{loop.loop_variable} - ({first})]"}),
    )
    last = symbolic.symstr(end - begin, cpp_mode=False)
    # Feed the finite scan's final state directly to its only successor readers. An interstate write-back would
    # prevent state fusion and the existing single-state GPU inlining. Rewire only a complete direct-state
    # continuation; every other shape retains the original write-back.
    wired: list[tuple[SDFGState, list[nodes.Tasklet]]] = []
    if (
        target == "gpu"
        and node.kind is StateScanKind.FINITE
        and parent is not sdfg
        and found.symbol not in sdfg.arrays
        and found.symbol not in (sdfg.constants_prop or ())
    ):
        successors = list(dict.fromkeys(edge.dst for edge in parent.out_edges(loop)))
        continuation: set[ControlFlowBlock] = set()
        work = [block for block in successors if block is not loop and block is not scan_state]
        while work:
            block = work.pop()
            if block in continuation:
                continue
            continuation.add(block)
            work.extend(edge.dst for edge in parent.out_edges(block) if edge.dst not in (loop, scan_state))
        interstate_use = any(
            found.symbol in edge.data.free_symbols or found.symbol in edge.data.assignments
            for edge in parent.edges()
            if edge.src in (loop, *continuation) and edge.dst in (loop, *continuation)
        )
        memlet_use = any(
            found.symbol in edge.data.free_symbols
            for block in continuation
            if isinstance(block, SDFGState)
            for edge in block.edges()
        )
        uses = {
            reader
            for block in continuation
            if isinstance(block, SDFGState)
            for reader in block.nodes()
            if found.symbol in reader.free_symbols
        }
        direct = {
            reader
            for block in successors
            if isinstance(block, SDFGState)
            for reader in block.nodes()
            if found.symbol in reader.free_symbols
        }
        if (
            continuation
            and uses == direct
            and direct
            and all(isinstance(block, SDFGState) for block in continuation)
            and all(isinstance(reader, nodes.Tasklet) for reader in direct)
            and not interstate_use
            and not memlet_use
            and all(
                found.symbol not in reader.in_connectors and found.symbol not in reader.out_connectors
                for reader in direct
            )
        ):
            for block in successors:
                if not isinstance(block, SDFGState):
                    continue
                readers = [
                    reader
                    for reader in block.nodes()
                    if isinstance(reader, nodes.Tasklet) and found.symbol in reader.free_symbols
                ]
                if readers:
                    wired.append((block, readers))
    if wired:
        for state, readers in wired:
            access = state.add_read(sequence)
            for reader in readers:
                reader.add_in_connector(found.symbol, dtype)
                state.add_edge(access, None, reader, found.symbol, Memlet(f"{sequence}[{last}]"))
    else:
        parent.add_state_after(loop, f"{loop.label}_end_state", assignments={found.symbol: f"{sequence}[{last}]"})
    sdfg.reset_cfg_list()


class _Scan(NamedTuple):
    """Matched scan recurrence: carry/delta slots with offsets; stride > 1 runs S residue-class scans."""

    op: ScanOp
    out_name: str
    scan_axis: int
    k_w: Any
    k_r: Any
    scan_stride: Any
    other_indices: list[Any]
    iter_start: Any
    iter_end: Any
    body_state: SDFGState
    scan_update_tasklet: nodes.Tasklet | None
    carry_in_conn: str
    delta_in_conn: str | None
    out_conn: str
    carry_anchor: nodes.Node
    literal_delta: str | None = None
    # Nested-body extension: when set, the body is wrapped in this inner LoopRegion
    # (data-parallel column loop in the cloudsc ``for_1133`` shape). The rewrite
    # emits a vector Scan -- a Map over the inner loop variable wrapping the
    # 1-D Scan along the outer (scan) axis. ``None`` for the flat v1-v5 case.
    inner_loop: LoopRegion | None = None
    # Direction: ``+1`` for the canonical forward iteration (write at
    # ``loop_var + k_w``); ``-1`` for the reverse iteration (write at
    # ``k_w - loop_var``) -- the cloudsc ``for_1079`` shape after
    # :class:`NormalizeNegativeStride` normalises the loop. With ``coef == -1``,
    # ``k_w`` / ``k_r`` hold the array constants (i.e. the array index visited
    # at the first iteration), and the rewrite emits seed-add Map subscripts
    # ``k_w - i`` instead of ``iter_start + k_w + i``. The reverse seed is not
    # applied there but folded into the delta heads beforehand (one seed
    # ``k_r - k`` per residue class ``k``; see :func:`_emit_seed_fold`).
    coef: int = 1


def _trip(start: Any, end: Any, facts: symbolic.Facts) -> Any:
    """Trip count of [start, end], clamped at 0 when the facts cannot prove it nonnegative."""
    trip = symbolic.simplify(end - start + 1)
    return trip if symbolic.provably_nonnegative(trip, facts) else sympy.Max(0, trip)


def _lift_nonempty(parent: ControlFlowRegion, loop: LoopRegion, sdfg: SDFG, rewrite) -> bool:
    """Run ``rewrite``; decline on ``False``. Clamps seed/head reads into bounds when the trip may be empty."""
    start, end = loop_analysis.get_init_assignment(loop), loop_analysis.get_loop_end(loop)
    facts = SymbolResolver().facts_at(parent)
    runs = start is None or end is None or symbolic.provably_nonnegative(end - start, facts)
    blocks = set(parent.nodes())
    if rewrite(parent) is False:
        return False
    if not runs:
        for block in parent.nodes():
            if block not in blocks:
                _clamp_carrier_reads(block, sdfg, facts)
    canon_stats.settle(loop, "lift:LiftScans")
    return True


def _clamp_carrier_reads(block: ControlFlowBlock, sdfg: SDFG, facts: symbolic.Facts) -> None:
    """Clamp point reads of arrays a new block writes into those arrays' bounds."""
    if isinstance(block, LoopRegion):
        return
    if isinstance(block, ControlFlowRegion | ConditionalBlock):
        for inner in block.nodes() if isinstance(block, ControlFlowRegion) else [b for _, b in block.branches]:
            _clamp_carrier_reads(inner, sdfg, facts)
        return
    if not isinstance(block, SDFGState):
        return
    written = {
        node.data for node in block.data_nodes() if is_written(block, node) and not sdfg.arrays[node.data].transient
    }
    for edge in block.edges():
        src = edge.src
        if not isinstance(src, nodes.AccessNode) or src.data not in written or edge.data.is_empty():
            continue
        memlet = edge.data
        on_subset = memlet.data == src.data
        subset = memlet.subset if on_subset else memlet.other_subset
        if subset is not None and all(b == e for b, e, _ in subset.ndrange()):
            clamped = _clamped(subset, sdfg.arrays[src.data].shape, facts)
            if on_subset:
                memlet.subset = clamped
            else:
                memlet.other_subset = clamped


def _clamped(subset: subsets.Range, shape: Sequence[Any], facts: symbolic.Facts) -> subsets.Range:
    def clamp(index: Any, extent: Any) -> Any:
        inside = symbolic.provably_nonnegative(index, facts) and symbolic.provably_nonnegative(
            extent - 1 - index, facts
        )
        return index if inside else sympy.Max(0, sympy.Min(index, extent - 1))

    return subsets.Range([(clamp(b, n), clamp(b, n), s) for (b, _e, s), n in zip(subset.ndrange(), shape)])


def descend_to_content_state_candidates(loop: ControlFlowRegion) -> list[tuple[SDFGState, LoopRegion | None]]:
    """Flat content states that could host the scan update; inner-loop entries carry their LoopRegion."""
    blocks = loop.nodes()
    inner_loop_regions = [b for b in blocks if isinstance(b, LoopRegion)]
    cond_blocks = [b for b in blocks if isinstance(b, ConditionalBlock)]
    states = [b for b in blocks if isinstance(b, SDFGState)]
    others = [b for b in blocks if not isinstance(b, (LoopRegion, SDFGState, ConditionalBlock))]
    if others:
        return []
    content_states = [s for s in states if len(s.nodes()) > 0]
    candidates: list[tuple[SDFGState, LoopRegion | None]] = []
    # Flat candidates at the outer body level: every content state is itself
    # a possible scan-update host (v5 case).
    if not inner_loop_regions and not cond_blocks:
        if len(content_states) == 1:
            candidates.append((content_states[0], None))
    else:
        # Each sibling inner LoopRegion is a candidate; recurse into each.
        for inner in inner_loop_regions:
            if not inner.loop_variable:
                continue
            inner_candidates = descend_to_content_state_candidates(inner)
            inner_state, deeper = inner_candidates[0] if inner_candidates else (None, None)
            if inner_state is None or deeper is not None:
                continue
            candidates.append((inner_state, inner))
        # ``ConditionalBlock`` branches: each branch's content state is also a
        # candidate (the cloudsc-like conditional-carry shape -- if/else
        # whose branches each implement a scan-update on the same carrier).
        # The matcher then picks the branch that has the scan-update tasklet;
        # the rewrite step also mutates any sibling branch's writes (see
        # ``_mutate_sibling_branches_to_zero_delta`` -- emitted post-match).
        for cb in cond_blocks:
            # Only a TOTAL conditional. A ``Scan`` writes every element of the carrier, so it can
            # stand in for a conditional only when some branch runs on every path. With no ``else``
            # the false path leaves the element untouched, and the nearest a scan can express is a
            # zero delta -- which still writes ``out[j] = out[j-1]`` and so flattens the untouched
            # elements to the seed instead of preserving them. TSVC s275
            # (``if aa[0,i] > 0: for j: aa[j,i] = aa[j-1,i] + bb[j,i]*cc[j,i]``) is that shape: its
            # unguarded columns came out constant down the column.
            if not any(cond is None for cond, _ in cb.branches):
                continue
            for cond, branch in cb.branches:
                branch_candidates = descend_to_content_state_candidates(branch)
                branch_state, deeper = branch_candidates[0] if branch_candidates else (None, None)
                if branch_state is None or deeper is not None:
                    continue
                candidates.append((branch_state, None))
    return candidates


def _carrier_read_edge(state: SDFGState, sdfg: SDFG, edge) -> Any:
    """The edge leaving the carrier's AccessNode that ``edge`` is fed by, through the transient wires
    :func:`_resolve_input` walks."""
    while sdfg.arrays[edge.src.data].transient:
        edge = state.in_edges(edge.src)[0]
    return edge


def _read_survives_rewrite(
    loop: LoopRegion, sdfg: SDFG, carriers: Any, severed: list[Any], rewritten: Sequence[SDFGState] = ()
) -> bool:
    """Refuse if any carrier read outside the severed/rewritten set would see pre-loop values."""
    gone = {id(edge) for edge in severed}
    for state in loop.states():
        if state in rewritten:
            continue
        for node in state.data_nodes():
            if node.data in carriers and any(
                not e.data.is_empty() and id(e) not in gone for e in state.out_edges(node)
            ):
                return True
    for region in loop.all_control_flow_regions():
        meta = region.get_meta_read_memlets(sdfg.arrays) if isinstance(region, ConditionalBlock) else []
        for memlet in [*meta, *(m for e in region.edges() for m in e.data.get_read_memlets(sdfg.arrays))]:
            if memlet.data in carriers:
                return True
    return False


def fission_blocked_scan_tasklets(loop: LoopRegion, owner: SDFG) -> bool:
    """Fission multi-output scan-update tasklets blocking the scan match, so each output lifts as its own scan.

    Two loop-carried prefix recurrences sharing one tasklet (independent scans over
    distinct carriers, possibly sharing read-only inputs) are not one scan, and one
    ``Scan`` node cannot hold two memory regions -- but each output lifts as its own
    scan once isolated. This fissions exactly those tasklets, using the shared
    :func:`~dace.transformation.passes.split_tasklets.plan_output_split` soundness
    (backward slices, cross-output reads, same-array order) plus scan-side guards
    (independent outputs, distinct carriers, full carrier coverage, classifiable
    updates, admissible unit strides). The caller re-runs ``_match_all``
    authoritatively. Only flat unmasked forward 1-D scans qualify; nested, masked,
    strided, multi-write and coupled shapes keep the existing refusal, unchanged.
    Returns whether anything was fissioned; ``False`` leaves the SDFG untouched.
    """
    from dace.transformation.passes.split_tasklets import (  # Avoid import loop (cf. loop_to_scan below)
        SplitTasklets,
        emit_output_split,
    )

    loop_var = loop.loop_variable
    if not loop_var:
        return False
    if (
        loop_analysis.get_init_assignment(loop) is None
        or loop_analysis.get_loop_end(loop) is None
        or loop_analysis.get_loop_stride(loop) != 1
    ):
        return False
    # Whole-SDFG walk at most once, and only when a multi-output tasklet exists to split.
    if not any(
        isinstance(n, nodes.Tasklet) and len(n.out_connectors) > 1 for state in loop.states() for n in state.nodes()
    ):
        return False
    symbol_lifted = SplitTasklets()._symbol_lifted_data(owner)
    for state, inner_loop in descend_to_content_state_candidates(loop):
        if inner_loop is not None or _enclosing_masked_conditional(state) is not None:
            continue
        plans = scan_fission_plans(state, loop, owner, loop_var, symbol_lifted)
        if plans is None:
            continue
        for tasklet, tasklet_plans in plans:
            emit_output_split(tasklet, state, tasklet_plans)
        return True
    return False


def match_fissioned_output_carry(state, tasklet, plan, update, out_name, loop_var, scan_axis, write_others, k_w, facts):
    """Carry edge and stride of one fissioned output, mirroring ``_find_scan_update_tasklet`` on the split tasklet.

    The split tasklet keeps exactly ``plan``'s inputs (same connectors, deep-copied
    subsets), so restricting the walk to those in-edges decides precisely what the
    authoritative match will see after fission. Returns ``(carry_edge, stride)``.
    """
    in_edges = {}
    for edge in state.in_edges(tasklet):
        if edge.dst_conn in plan.input_reads and edge.data is not None and not edge.data.is_empty():
            in_edges[edge.dst_conn] = edge
    if sorted(in_edges) != sorted(plan.input_reads) or sorted(plan.input_reads) != list(update.operands):
        return None
    carry_edge = None
    delta_edge = None
    scan_stride = None
    ambiguous = False
    for edge in state.in_edges(tasklet):
        if edge.dst_conn not in plan.input_reads or edge.data is None or edge.data.is_empty():
            continue
        src_name, src_subset = _resolve_input(state, edge)
        if src_name == out_name and src_subset is not None:
            r_axis, k_r_cand, r_others, r_coef = classify_subset(src_subset, loop_var)
            if r_axis == scan_axis and _same_other_indices(r_others, write_others) and r_coef == 1:
                try:
                    diff = symbolic.simplify(k_w - k_r_cand)
                except Exception:
                    diff = None
                stride_val = admissible_scan_stride(diff, facts)
                if stride_val is not None:
                    if carry_edge is not None:
                        ambiguous = True
                        break
                    carry_edge = edge
                    scan_stride = stride_val
                    continue
        if delta_edge is not None:
            delta_edge = None
            break
        if src_name == out_name:
            ambiguous = True
            break
        delta_edge = edge
    if ambiguous or carry_edge is None or scan_stride is None:
        return None
    if scan_stride != 1 or (delta_edge is None and update.literal is None):
        return None
    return carry_edge, scan_stride


def scan_fission_plans(state, loop, owner, loop_var, symbol_lifted):
    """Validated fission plans for one flat unmasked content state, or None to keep the loop sequential.

    Every carrier written in the state must come from exactly one output of a
    splittable multi-output tasklet, each an independent scan update, with the
    loop-level guards (carrier reads, distinct reads, surviving reads, interstate
    bounds) holding on the current graph -- fission preserves reads, writes and
    subsets, so the authoritative re-match decides identically. Anything else
    (coupled or muxed outputs, non-scan updates, extra writers) refuses here, and
    the caller falls through without touching the SDFG.
    """
    from dace.transformation.passes.split_tasklets import output_edges, plan_output_split

    carriers = _find_carried_arrays(state, owner, loop_var)
    if not carriers:
        return None
    multis = [
        n
        for n in state.nodes()
        if isinstance(n, nodes.Tasklet) and len(n.out_connectors) > 1 and n.code.language == dtypes.Language.Python
    ]
    if not multis:
        return None
    facts = SymbolResolver().facts_at(state)
    bound = {name for edge in loop.all_interstate_edges() for name in edge.data.assignments}
    fission = []
    covered = {}
    severed = []
    for tasklet in multis:
        plans = plan_output_split(tasklet, state, symbol_lifted)
        if plans is None:
            out_edges_any = output_edges(tasklet, state)
            if out_edges_any is None or any(
                e.data is not None and e.data.data in carriers for e in state.out_edges(tasklet) if e.src_conn
            ):
                return None
            continue
        out_edges = output_edges(tasklet, state)
        if out_edges is None:
            return None
        for plan in plans:
            if plan.cross_reads:
                return None
            edge = out_edges.get(plan.out_conn)
            if edge is None or edge.data is None or edge.data.subset is None:
                return None
            if not isinstance(edge.dst, nodes.AccessNode) or edge.dst.data not in carriers:
                return None
            out_name = edge.dst.data
            if out_name in covered:
                return None
            scan_axis, k_w, write_others, write_coef = classify_subset(edge.data.subset, loop_var)
            if scan_axis is None or k_w is None or write_others is None or write_coef != 1 or write_others:
                return None
            update = scan_update(
                nodes.Tasklet(
                    f"{tasklet.label}_scanprobe", dict.fromkeys(plan.input_reads), {plan.out_conn: None}, plan.code
                )
            )
            if update is None:
                return None
            matched = match_fissioned_output_carry(
                state, tasklet, plan, update, out_name, loop_var, scan_axis, write_others, k_w, facts
            )
            if matched is None:
                return None
            carry_edge, scan_stride = matched
            k_r = symbolic.simplify(k_w - scan_stride)
            if not carrier_reads_admissible(state, out_name, loop_var, scan_axis, write_others, k_w, k_r, 1):
                return None
            if bound & {str(s) for expr in (k_w, k_r) for s in as_basic(expr).free_symbols}:
                return None
            covered[out_name] = (tasklet, plan, edge, update, carry_edge)
            severed.append(_carrier_read_edge(state, owner, carry_edge))
        fission.append((tasklet, plans))
    for name in carriers:
        writes = [
            e
            for n in state.data_nodes()
            if n.data == name
            for e in state.in_edges(n)
            if e.data is not None and e.data.subset is not None
        ]
        if len(writes) != 1 or writes[0].data.wcr is not None:
            return None
    if set(covered) != set(carriers):
        return None
    for st in loop.states():
        for node in st.data_nodes():
            if st.in_degree(node) == 0:
                continue
            desc = owner.arrays.get(node.data)
            if desc is None or desc.transient:
                continue
            if node.data not in covered:
                return None
    carrier_reads = {name: set() for name in carriers}
    for st in loop.states():
        for n in st.data_nodes():
            if n.data not in carriers:
                continue
            for e in st.out_edges(n):
                if e.data is None or e.data.is_empty():
                    continue
                sub = e.data.subset if e.data.data == n.data else e.data.other_subset
                carrier_reads[n.data].add(
                    str(sub) if sub is not None else str(subsets.Range.from_array(n.sdfg.arrays[n.data]))
                )
    for subs in carrier_reads.values():
        if len(subs) > 1:
            return None
    if _read_survives_rewrite(loop, owner, set(carriers), severed, []):
        return None
    for out_name, (tasklet, plan, edge, update, carry_edge) in covered.items():
        read = _carrier_read_edge(state, owner, carry_edge)
        if any(str(w.data.subset) == str(read.data.subset) for w in state.in_edges(read.src) if not w.data.is_empty()):
            return None
    return fission


def _match_all(loop: LoopRegion, sdfg: SDFG, allow_multi_slot: bool = False) -> list[_Scan]:
    """Match every independent scan recurrence; refuse unless every loop-carried array matches (partial scans are unsafe)."""
    start = loop_analysis.get_init_assignment(loop)
    end = loop_analysis.get_loop_end(loop)
    stride = loop_analysis.get_loop_stride(loop)
    if start is None or end is None or stride is None or stride != 1:
        return []

    # Body shape: either (a) a single flat content state (the v1-v5 case --
    # only tasklets and AccessNodes), or (b) one or more nested ``LoopRegion``
    # candidates that themselves wrap a flat content state (the cloudsc
    # ``for_1133`` case -- outer scan over levels containing an inner data-
    # parallel column loop, possibly alongside slice-prep inner loops or
    # extra content states). Empty wrapper states are tolerated -- see
    # ``apply_pass``. Each candidate ``(state, inner_loop)`` is tried; the
    # first one whose state has carriers + matchable scan-update wins.
    candidates = descend_to_content_state_candidates(loop)
    if not candidates:
        return []
    matched: list[_Scan] | None = None
    for state, inner_loop in candidates:
        bad_node = False
        for n in state.nodes():
            if not isinstance(n, (nodes.Tasklet, nodes.AccessNode)):
                bad_node = True
                break
        if bad_node:
            continue
        carriers = _find_carried_arrays(state, sdfg, loop.loop_variable)
        if not carriers:
            continue
        cand_matched: list[_Scan] = []
        cand_failed = False
        for out_name in carriers:
            slots = match_carrier_slots(loop.loop_variable, sdfg, state, out_name, start, end)
            if not slots or (len(slots) > 1 and _enclosing_masked_conditional(state) is not None):
                # Multi-slot rewrite has no identity fill: a skipped iteration would scan uninitialized deltas.
                cand_failed = True
                break
            for info in slots:
                if inner_loop is not None:
                    info = info._replace(inner_loop=inner_loop)
                    if not _other_indices_match_inner(info.other_indices, inner_loop.loop_variable):
                        cand_failed = True
                        break
                cand_matched.append(info)
            if cand_failed:
                break
        if cand_failed or not cand_matched:
            continue
        matched = cand_matched
        break
    if matched is None:
        return []
    # The vector rewrite emits one forward unit-stride seed
    if any(s.inner_loop is not None and (s.coef != 1 or s.scan_stride != 1) for s in matched):
        return []
    # An index bound inside the body changes per iteration: it is no fixed slot of a scan
    bound = {name for edge in loop.all_interstate_edges() for name in edge.data.assignments}
    for info in matched:
        indices = [info.k_w, info.k_r, *(expr for _, expr in info.other_indices)]
        if bound & {str(sym) for expr in indices for sym in as_basic(expr).free_symbols}:
            return []

    # Body may write only the carriers we matched. Any other non-transient write
    # would need ``lastprivate``-style preservation that the rewrite doesn't model.
    carrier_set = {s.out_name for s in matched}
    for st in loop.states():
        for node in st.data_nodes():
            if st.in_degree(node) == 0:
                continue
            desc = sdfg.arrays.get(node.data)
            if desc is None or desc.transient:
                continue
            if node.data not in carrier_set:
                return []

    # A matched carrier written by a sibling block of the loop (outside the loop
    # body but in its containing region) is the scan's SEED -- the pre-loop value
    # ``out[iter_start + k_r, ...]`` the seed-add reads back.
    #
    # For a FORWARD FLAT 1-D scan (``coef == 1``, no inner/vector axis, no
    # non-scan ``other_indices``) that seed is consumed correctly with no extra
    # work: :func:`_emit_seed_add` reads the seed slot straight from the LIVE
    # array after the sibling state runs, and the scan writes only
    # ``out[iter_start + k_w + _i]`` for ``_i >= 0`` -- strictly ahead of the read
    # slot ``iter_start + k_r`` (``k_w > k_r``), so the seed slot is never
    # overwritten. So an in-kernel seed like ``a[0] = x[0]`` before
    # ``for i: a[i] = a[i-1] + x[i]`` (TSVC ``fission_dep_then_indep`` /
    # ``fission_dep_const_offset``) lifts safely.
    #
    # The NESTED / per-row 2-D seed shape (``flux[i, 0] = fall[i, 0]`` before the
    # inner ``for k`` prefix scan; Thomas's ``x[i, K-1] = dp[K-1]`` backward
    # sweep) is NOT yet seed-captured into the carry buffer, so it stays refused.
    seed_captured = all(s.coef == 1 and s.inner_loop is None and not s.other_indices for s in matched)
    parent = loop.parent_graph
    if parent is not None and not seed_captured:
        sibling_blocks = [b for b in parent.nodes() if b is not loop]
        for sb in sibling_blocks:
            sb_blocks: Sequence[ControlFlowBlock] = (
                list(sb.states()) if isinstance(sb, (ControlFlowRegion, LoopRegion)) else [sb]
            )
            for sb_block in sb_blocks:
                if not isinstance(sb_block, SDFGState):
                    continue
                st = sb_block
                for node in st.data_nodes():
                    if st.in_degree(node) == 0:
                        continue
                    if node.data in carrier_set:
                        return []

    # Refuse when the body reads the carrier at more than one distinct subset
    # (multi-step recurrence ``b[i] = b[i+1] + b[i+2] + a[i]``, or a stencil
    # whose in-place carrier is read at several offsets -- seidel_2d's
    # ``A[i,j] = (A[i-1,j-1] + ... + A[i,j-1] + A[i,j+1] + ... ) / 9``). The
    # scan rewrite emits a single carry buffer for the one-step recurrence the
    # matcher accepted; any OTHER carrier read at a different offset is NOT
    # routed through that buffer and remains a direct array load. For an
    # in-place carrier (read AND written) those direct loads see the wrong
    # values once the scan reorders iterations.
    #
    # The distinct read subsets must be AGGREGATED ACROSS ALL AccessNodes of
    # the carrier, not counted per node: after ``SplitTasklets`` a 9-point
    # stencil reads the carrier through nine SEPARATE single-edge AccessNodes,
    # so a per-node tally sees ``1`` at each and never trips. Aggregating
    # restores the documented "the body reads the carrier at more than one
    # distinct subset" intent. A legitimate scan reads its carrier at exactly
    # the one carry offset, so its aggregate count is 1 and it still matches.
    #
    # Multi-slot exception: several INDEPENDENT scans on distinct constant slots
    # of one carrier (``acc[0,i-1]``, ``acc[1,i-1]``, ...) legitimately read the
    # carrier at as many distinct subsets as there are matched slots -- one carry
    # read per slot, none of them a stencil. When ``allow_multi_slot`` is set,
    # permit up to ``infos_per_array[name]`` distinct reads (a genuine extra
    # stencil read within a slot still trips the guard).
    infos_per_array: dict[str, int] = {}
    for s in matched:
        infos_per_array[s.out_name] = infos_per_array.get(s.out_name, 0) + 1
    # The subset counted must be the one on the CARRIER's side of the edge. An AccessNode ->
    # AccessNode copy names the DESTINATION in ``data`` and parks the carrier's own range in
    # ``other_subset``, so reading ``.subset`` blindly reports the destination's scalar slot
    # ``0`` for every read and collapses ``a[i]``, ``a[i-1]`` and ``a[i-2]`` into ONE distinct
    # subset -- the guard then "proves" a one-step recurrence that is not there and TSVC s322
    # (``a[i] = a[i] + a[i-1]*b[i] + a[i-2]*c[i]``) is lifted to a scan, off by max|diff| 3.1.
    # Only reachable on a SECOND canonicalize: the first run reads the carrier through
    # ``_assign_*`` tasklets, whose memlets are already written from the carrier's side, and the
    # AccessNode -> AccessNode form the later cleanup leaves behind is what flips the side.
    carrier_reads: dict[str, set] = {name: set() for name in carrier_set}
    for st in loop.states():
        for n in st.data_nodes():
            if n.data not in carrier_set:
                continue
            for e in st.out_edges(n):
                if e.data is None or e.data.is_empty():
                    continue
                sub = e.data.get_src_subset(e, st)
                # No carrier-side range spelled out means the whole array is read; say so rather
                # than skipping the edge, which would under-count the distinct reads.
                carrier_reads[n.data].add(
                    str(sub) if sub is not None else str(subsets.Range.from_array(st.sdfg.arrays[n.data]))
                )
    for name, subs in carrier_reads.items():
        allowed = infos_per_array.get(name, 1) if allow_multi_slot else 1
        if len(subs) > allowed:
            return []

    # The multi-slot shape (several matched scan recurrences on the SAME carrier
    # array at distinct constant slots -- ``acc[0, i]``, ``acc[1, i]``, ...) is
    # refused on the default per-info ``rewrite_scan_loop`` path: that path's write lookup
    # is ambiguous with several carrier writes in one body. Callers that want the
    # dedicated :func:`_rewrite_multi_slot` (which reroutes each slot to its own
    # delta buffer and emits a per-slot Scan + seed-add) pass
    # ``allow_multi_slot=True``. Keyed on the count of matched infos per array
    # (not raw write subsets) so a single scan with an extra side-effect write to
    # the carrier (the v5 fused-body shape -- one matched info) is NOT refused;
    # the multi-*array* case (one info per distinct array, e.g. cloudsc pfsqrf's
    # five different carriers) is likewise untouched.
    if not allow_multi_slot and any(c > 1 for c in infos_per_array.values()):
        return []

    # A masked scan -- the update sitting in one ``ConditionalBlock`` branch -- is only
    # liftable when every OTHER branch HOLDS the carrier (``else: out[i] = out[i-1]``).
    # The rewrite zero-fills the delta buffer for the skipped iterations and drops the
    # sibling's write, which reproduces a hold and nothing else: a sibling that writes a
    # value of its own would lose it, and the scan would carry a running sum through
    # iterations that never had one.
    if any(not _sibling_branches_hold_the_carry(s, loop) for s in matched):
        return []
    severed = [
        _carrier_read_edge(
            s.body_state,
            sdfg,
            next(e for e in s.body_state.in_edges(s.scan_update_tasklet) if e.dst_conn == s.carry_in_conn),
        )
        for s in matched
    ]
    # A hold branch is dropped whole by :func:`_mutate_sibling_branches_to_zero_delta`.
    holds = [
        state
        for s in matched
        if (cond := _enclosing_masked_conditional(s.body_state)) is not None
        for _, branch in cond.branches
        for state in branch.states()
        if state is not s.body_state
    ]
    if _read_survives_rewrite(loop, sdfg, carrier_set, severed, holds):
        return []
    # A carry read of what this iteration wrote is no recurrence
    for s, read in zip(matched, severed):
        if any(
            str(w.data.subset) == str(read.data.subset)
            for w in s.body_state.in_edges(read.src)
            if not w.data.is_empty()
        ):
            return []
    return matched


def _enclosing_masked_conditional(state: SDFGState) -> ConditionalBlock | None:
    """Innermost ConditionalBlock masking the body state inside its scan loop, else None."""
    cur = state.parent_graph
    while cur is not None and not isinstance(cur, ConditionalBlock):
        if isinstance(cur, LoopRegion) and cur.loop_variable:
            return None
        cur = cur.parent_graph
    return cur


def _writes_only_the_carry_slot(state: SDFGState, write_an: nodes.AccessNode, info: "_Scan", loop_var: str) -> bool:
    """``True`` iff every value reaching ``write_an`` comes from reading the carrier at
    its own carry slot -- i.e. the branch is the hold ``out[i + k_w] = out[i + k_r]``."""
    roots: list[nodes.AccessNode] = []
    seen = set()
    worklist = [write_an]
    while worklist:
        cur = worklist.pop()
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        in_edges = state.in_edges(cur)
        if not in_edges:
            if not isinstance(cur, nodes.AccessNode):
                return False  # a source that is not data cannot be the held carrier
            roots.append(cur)
            continue
        if isinstance(cur, nodes.Tasklet) and not _is_pure_copy_tasklet(cur):
            return False  # ``out[i] = out[i-1] * 2`` is computed from the carrier, it does not hold it
        worklist.extend(e.src for e in in_edges)
    if not roots:
        return False
    for root in roots:
        if root.data != info.out_name:
            return False
        for oe in state.out_edges(root):
            if oe.data is None or oe.data.is_empty():
                continue
            axis, k, others, coef = classify_subset(oe.data.subset, loop_var)
            if (
                axis != info.scan_axis
                or coef != info.coef
                or symbolic.equal(k, info.k_r) is False
                or not _same_other_indices(others, info.other_indices)
            ):
                return False
    return True


def _sibling_branches_hold_the_carry(info: "_Scan", loop: LoopRegion) -> bool:
    """``True`` when the matched update is unmasked, or when every sibling branch either
    leaves the carrier alone or holds it (see :func:`_writes_only_the_carry_slot`)."""
    cond = _enclosing_masked_conditional(info.body_state)
    if cond is None:
        return True
    for _cond_expr, branch in cond.branches:
        for state in branch.states():
            if state is info.body_state:
                continue
            write_an = _find_carried_write_an(state, info.out_name)
            if write_an is None:
                continue
            if not _writes_only_the_carry_slot(state, write_an, info, loop.loop_variable):
                return False
    return True


def _other_indices_match_inner(other_indices: list[Any], inner_var: str) -> bool:
    """Non-scan axes are one inner-var axis plus loop-invariant axes used as the vector Map dim."""
    inner_sym = symbolic.pystr_to_symbolic(inner_var)
    inner_count = 0
    for _axis, expr in other_indices:
        try:
            e_sym = symbolic.pystr_to_symbolic(str(expr))
        except Exception:
            return False
        try:
            is_inner = bool(symbolic.simplify(as_expr(e_sym) - as_expr(inner_sym)) == 0)
        except Exception:
            is_inner = False
        if is_inner:
            inner_count += 1
            continue
        # Axis is non-inner: must NOT reference inner_var at all (else it's a
        # composite axis that we can't safely separate from the Map dim).
        if inner_var in {str(s) for s in e_sym.free_symbols}:
            return False
    return inner_count == 1


def scan_candidates(
    loop_variable: str, sdfg: SDFG, state: SDFGState, out_name: str, iter_start: Any, iter_end: Any
) -> list[_Scan]:
    """Every write of the carrier ``out_name`` in ``state`` whose subset and scan-update tasklet form a valid scan
    recurrence: one per write when the fused body writes the carrier at several subsets."""
    candidates = []
    for write_edge in _iter_write_edges(state, out_name):
        if write_edge.data is None or write_edge.data.subset is None:
            continue
        write_axis, k_w, write_others, write_coef = classify_subset(write_edge.data.subset, loop_variable)
        if write_axis is None or k_w is None or write_others is None:
            continue
        cand = _find_scan_update_tasklet(
            state, sdfg, out_name, loop_variable, write_axis, write_others, k_w, write_coef
        )
        if cand is None:
            continue
        tasklet, carry_edge, delta_edge, op, carry_anchor, scan_stride, literal_delta = cand
        out_edges_t = [e for e in state.out_edges(tasklet) if e.src_conn is not None and not e.data.is_empty()]
        if len(out_edges_t) != 1:
            continue
        # The value STORED to the carrier must be the scan update's OWN result, reaching the write
        # through copies only. A body may extend the per-iteration delta computation downstream of
        # the scan update, but nothing may sit BETWEEN it and the carrier write: ``out[i] =
        # out[i-1]*x[i] + x[i]`` offers ``_Mult_`` as a perfectly-shaped PRODUCT update whose result
        # is then post-processed, and lifting that as a product scan silently computes something
        # else. It is a first-order LINEAR recurrence -- a different monoid, not a plain scan -- so
        # it has to be refused rather than mis-lifted.
        if not _stores_scan_result(state, write_edge, tasklet, op):
            continue
        k_r = symbolic.simplify(k_w - scan_stride if write_coef == 1 else k_w + scan_stride)
        if not carrier_reads_admissible(state, out_name, loop_variable, write_axis, write_others, k_w, k_r, write_coef):
            continue
        candidates.append(
            _Scan(
                op=op,
                out_name=out_name,
                scan_axis=write_axis,
                k_w=k_w,
                k_r=k_r,
                scan_stride=scan_stride,
                other_indices=write_others,
                iter_start=iter_start,
                iter_end=iter_end,
                body_state=state,
                scan_update_tasklet=tasklet,
                carry_in_conn=carry_edge.dst_conn,
                delta_in_conn=delta_edge.dst_conn if delta_edge is not None else None,
                out_conn=out_edges_t[0].src_conn,
                carry_anchor=carry_anchor,
                literal_delta=literal_delta,
                coef=write_coef,
            )
        )
    return candidates


def match_carrier_slots(
    loop_variable: str, sdfg: SDFG, state: SDFGState, out_name: str, iter_start: Any, iter_end: Any
) -> list[_Scan]:
    """Match the scan recurrence(s) for carrier ``out_name``: one match, or several pairwise-disjoint constant slots
    with matching scan shape (cloudsc ``for_430``); empty list otherwise."""
    candidates = scan_candidates(loop_variable, sdfg, state, out_name, iter_start, iter_end)
    if len(candidates) == 1 or _multi_slot_compatible(candidates):
        return candidates
    return []


def _multi_slot_compatible(candidates) -> bool:
    """Whether candidates share one scan shape on distinct constant slots."""
    if len(candidates) < 2:
        return False
    ref = candidates[0]
    seen_keys = set()
    for c in candidates:
        if c.op != ref.op or c.scan_axis != ref.scan_axis:
            return False
        if c.k_w != ref.k_w or c.k_r != ref.k_r or c.scan_stride != ref.scan_stride:
            return False
        # ``other_indices`` axes must be the same set; the constants may differ.
        if {a for a, _ in c.other_indices} != {a for a, _ in ref.other_indices}:
            return False
        key = tuple(sorted((a, str(e)) for a, e in c.other_indices))
        if key in seen_keys:
            return False
        seen_keys.add(key)
    return True


def _acc_used_outside_body(sdfg: SDFG, acc_name: str, body_state: SDFGState) -> bool:
    """Whether acc is read outside the body, forcing a post-loop writeback of the final value."""
    for sd in sdfg.all_sdfgs_recursive():
        for state in sd.states():
            if state is body_state:
                continue
            for n in state.data_nodes():
                if n.data == acc_name and state.out_degree(n) > 0:
                    # ``acc`` is read in this state -- a downstream consumer.
                    return True
        for ise in sd.all_interstate_edges():
            for s in ise.data.free_symbols:
                if str(s) == acc_name:
                    return True
            for rhs in (ise.data.assignments or {}).values():
                if acc_name in str(rhs):
                    return True
    return False


def _find_carried_arrays(state: SDFGState, sdfg: SDFG, loop_var: str) -> list[str]:
    """Non-transient arrays read and written on loop_var-dependent subsets; descends into NestedSDFG maps."""
    arrays_with_carrier_subset: set = set()
    for e in state.edges():
        m = e.data
        if m is None or m.data is None or m.subset is None:
            continue
        desc = sdfg.arrays.get(m.data)
        if desc is None or desc.transient:
            continue
        if _subset_uses(m.subset, loop_var):
            arrays_with_carrier_subset.add(m.data)

    # Descend into NestedSDFG scopes within this state (Map bodies after L2M).
    # An inner memlet ``pfsqrf[jk, jl]`` whose inner symbol ``jk`` is bound via
    # ``symbol_mapping`` to the outer ``loop_var`` flags ``pfsqrf`` as a carrier.
    arrays_with_carrier_subset.update(_find_carried_arrays_via_nested(state, sdfg, loop_var))

    reads: set = set()
    writes: set = set()
    for n in state.data_nodes():
        desc = sdfg.arrays.get(n.data)
        if desc is None or desc.transient:
            continue
        if n.data not in arrays_with_carrier_subset:
            continue
        if is_written(state, n):
            writes.add(n.data)
        if state.out_degree(n) > 0:
            reads.add(n.data)
    return sorted(reads & writes)


def _find_carried_arrays_via_nested(state: SDFGState, sdfg: SDFG, loop_var: str) -> set:
    """Outer carrier names whose inner NestedSDFG memlets carry the outer loop var."""
    flagged: set = set()
    for n in state.nodes():
        if not isinstance(n, nodes.NestedSDFG):
            continue
        # Build the connector -> outer-array map by looking at the cross edges.
        conn_to_outer: dict[str, str] = {}
        for e in state.in_edges(n):
            if e.dst_conn and e.data is not None and e.data.data is not None:
                conn_to_outer[e.dst_conn] = e.data.data
        for e in state.out_edges(n):
            if e.src_conn and e.data is not None and e.data.data is not None:
                conn_to_outer[e.src_conn] = e.data.data
        # Inner symbols that bind to the outer ``loop_var``. ``symbol_mapping``
        # is ``{inner_sym: outer_expr}``: collect inner_sym keys whose mapped
        # outer expression has ``loop_var`` as a free symbol.
        inner_syms_carrying: set = set()
        for inner_sym, outer_expr in n.symbol_mapping.items():
            try:
                outer_sym_strs = {str(s) for s in symbolic.pystr_to_symbolic(str(outer_expr)).free_symbols}
            except Exception:
                outer_sym_strs = {str(outer_expr)}
            if loop_var in outer_sym_strs:
                inner_syms_carrying.add(inner_sym)
        # Walk inner SDFG memlets; for each that uses one of those inner
        # symbols, flag the corresponding outer array.
        for inner_state in n.sdfg.states():
            for e in inner_state.edges():
                m = e.data
                if m is None or m.data is None or m.subset is None:
                    continue
                inner_desc = n.sdfg.arrays.get(m.data)
                if inner_desc is None:
                    continue
                # The inner-side data name == the connector name (DaCe binds
                # connector -> inner descriptor by name). Map back to outer.
                outer_name = conn_to_outer.get(m.data)
                if outer_name is None:
                    continue
                outer_desc = sdfg.arrays.get(outer_name)
                if outer_desc is None or outer_desc.transient:
                    continue
                # The subset uses ``loop_var`` (after mapping) if any of the
                # inner symbols carrying ``loop_var`` appears in the subset's
                # free symbols.
                inner_subset_syms = {str(s) for s in m.subset.free_symbols}
                if inner_subset_syms & inner_syms_carrying:
                    flagged.add(outer_name)
        # Recurse one more level for safety (NSDFG inside NSDFG).
        for inner_state in n.sdfg.states():
            flagged.update(_find_carried_arrays_via_nested(inner_state, n.sdfg, loop_var))
    return flagged


def _find_unique_write_edge(state: SDFGState, name: str):
    """Unique write edge to a carrier access, else None on ambiguity."""
    found = None
    for n in state.data_nodes():
        if n.data != name:
            continue
        ins = list(state.in_edges(n))
        if not ins:
            continue
        if len(ins) > 1 or found is not None:
            return None
        found = ins[0]
    return found


def _iter_write_edges(state: SDFGState, name: str) -> list[Any]:
    """Every write edge to a carrier access, trying each subset in turn."""
    edges: list[Any] = []
    for n in state.data_nodes():
        if n.data != name:
            continue
        edges.extend(state.in_edges(n))
    return edges


def _divisor_symbols(expr) -> set:
    """Symbols used as divisors, hence >= 1 rather than merely >= 0."""
    out: set = set()
    for node in sympy.preorder_traversal(expr):
        if isinstance(node, (symbolic.IntegerDivision, symbolic.int_ceil)) and len(node.args) > 1:
            out |= node.args[1].free_symbols
    return out


def provably_nonpositive_stride(expr, facts: symbolic.Facts) -> bool:
    """Whether the stride is provably <= 0 under the loop facts."""
    if not isinstance(expr, sympy.Basic):
        return False
    if expr.is_nonpositive is True:
        return True
    positive = symbolic.Predicate.POSITIVE
    divisors = sorted({str(symbol) for symbol in _divisor_symbols(expr)})
    facts = facts.with_relations(symbolic.predicate_relation(positive, symbolic.symbol(name)) for name in divisors)
    return symbolic.provably_nonnegative(-expr, facts)


def admissible_scan_stride(diff, facts: symbolic.Facts):
    """Positive constant stride, or symbolic stride of unproven sign guarded at runtime by stride >= 1."""
    if diff is None or not isinstance(diff, sympy.Basic):
        return None
    if diff.is_Integer:
        return int(as_expr(diff)) if int(as_expr(diff)) >= 1 else None
    # Symbolic: admit an integer-typed stride whose sign is not provably non-positive. A
    # provably ``<= 0`` stride can never satisfy the residue-class scan's ``stride >= 1``
    # validity condition, so specializing it would only ever emit a dead scan branch behind
    # an always-false guard, leaving the pinned sequential fallback to run every time.
    # Refusing the match instead lets the loop reach ``LoopToMap``, whose own dependency
    # proof lifts it to an unconditional Map when the read/write regions are disjoint.
    if symbolic.integral_quotient(diff) and not provably_nonpositive_stride(diff, facts):
        return diff
    return None


def residue_classes_too_narrow_for_gpu(infos: list["_Scan"]) -> bool:
    """Refuse constant-stride residue-class scans on GPU: width S is compile-time-constant."""
    return bool(infos) and all(isinstance(i.scan_stride, int) and i.scan_stride > 1 for i in infos)


def _stride_disproven(infos: list["_Scan"], facts: symbolic.Facts) -> bool:
    """Whether ``facts`` prove some matched scan's symbolic stride below 1, where no residue-class scan runs: the
    fallback of a ``stride >= 1`` specialization (:meth:`LiftScans.specialize_scan_under_stride_guard`)."""
    for info in infos:
        s = as_basic(info.scan_stride) if isinstance(info.scan_stride, symbolic.SymExpr) else info.scan_stride
        if isinstance(s, sympy.Basic) and not s.is_Integer and loop_analysis._provably_le(s, 0, facts):
            return True
    return False


def _symbolic_stride_guard(infos: list["_Scan"], facts: symbolic.Facts) -> str | None:
    """Conjoined stride >= 1 predicates for symbolic strides not proven positive."""
    conds: list[str] = []
    seen = set()
    for info in infos:
        s = as_basic(info.scan_stride) if isinstance(info.scan_stride, symbolic.SymExpr) else info.scan_stride
        if isinstance(s, sympy.Basic) and not s.is_Integer and not loop_analysis._provably_le(1, s, facts):
            cond = f"({symbolic.symstr(s)}) >= 1"
            if cond not in seen:
                seen.add(cond)
                conds.append(cond)
    return " && ".join(conds) if conds else None


def stride_guard_is_statically_dischargeable(infos: list["_Scan"], facts: symbolic.Facts) -> bool:
    """Guard is redundant when span <= stride for every guarded term: no two iterations conflict, so a bare Map is exact."""
    guarded = False
    for info in infos:
        s = as_basic(info.scan_stride) if isinstance(info.scan_stride, symbolic.SymExpr) else info.scan_stride
        if not (isinstance(s, sympy.Basic) and not s.is_Integer and not loop_analysis._provably_le(1, s, facts)):
            return False  # a real recurrence beside the guarded one: no bare Map
        guarded = True
        if info.iter_start is None or info.iter_end is None:
            return False
        span_end = symbolic.simplify(info.iter_end, facts)  # inclusive last index
        span_top = symbolic.simplify(as_expr(symbolic.pystr_to_symbolic(info.iter_start)) + as_expr(s) - 1, facts)
        if not loop_analysis._provably_le(span_end, span_top, facts):
            return False
    return guarded


def _find_scan_update_tasklet(
    state: SDFGState, sdfg: SDFG, out_name: str, loop_var: str, scan_axis: int, write_others, k_w, write_coef=1
):
    """Body tasklet computing carry OP delta, with its carry/delta edges and stride."""
    for node in state.nodes():
        update = scan_update(node) if isinstance(node, nodes.Tasklet) else None
        if update is None:
            continue
        op = update.op
        # A dependency token edge (no connector) orders the tasklet but carries no operand.
        in_edges = [e for e in state.in_edges(node) if e.dst_conn is not None and not e.data.is_empty()]
        out_edges = [e for e in state.out_edges(node) if e.src_conn is not None and not e.data.is_empty()]
        if len(out_edges) != 1:
            continue
        # The rewrite replaces the whole expression by the delta: every input must be a bare operand of ``op``.
        # ``carry OP delta`` has two data inputs; ``carry + literal`` one (TSVC s242 ``a[i] = a[i-1] + 0.5 + ...``).
        if sorted(e.dst_conn for e in in_edges) != list(update.operands):
            continue
        literal_delta = update.literal
        carry_edge = None
        delta_edge = None
        carry_anchor = None
        scan_stride = None
        ambiguous = False
        for e in in_edges:
            src_name, src_subset = _resolve_input(state, e)
            if src_name == out_name and src_subset is not None:
                r_axis, k_r_cand, r_others, r_coef = classify_subset(src_subset, loop_var)
                # Carry-read must have the SAME coefficient on the scan axis as
                # the write (both forward or both reverse). Otherwise we'd be
                # mixing iteration directions, which the scan rewrite can't
                # express.
                # Accept any *positive integer* scan stride in iter order:
                #   forward (coef +1): stride = k_w - k_r
                #   reverse (coef -1): stride = k_r - k_w   (write moves DOWN
                #     in array order; read at higher array index = prior iter's
                #     write target)
                # ``1`` is the contiguous scan; ``S > 1`` is the residue-class
                # scan that the ``Scan`` libnode's ``stride`` property handles
                # natively (TSVC s1221 ``b[i] = b[i-4] + a[i]``).
                if r_axis == scan_axis and _same_other_indices(r_others, write_others) and r_coef == write_coef:
                    try:
                        diff = symbolic.simplify((k_w - k_r_cand) if write_coef == 1 else (k_r_cand - k_w))
                    except Exception:
                        diff = None
                    stride_val = admissible_scan_stride(diff, SymbolResolver().facts_at(state))
                    if stride_val is not None:
                        if carry_edge is not None:
                            ambiguous = True
                            break
                        carry_edge = e
                        carry_anchor = e.src
                        scan_stride = stride_val
                        continue
            if delta_edge is not None:
                # Two non-carry inputs -- this isn't the scan-update tasklet.
                delta_edge = None
                break
            # An edge that reads the carry array ``out`` but did NOT match the
            # carry shape is an extra read of the carry at a different position
            # (e.g. TSVC s2111: ``aa[j, i] = (aa[j, i-1] + aa[j-1, i]) / 1.9``
            # -- ``aa[j-1, i]`` reads ``aa`` at a different ROW). The body's
            # recurrence is then *not* a pure scan ``out[i] = out[i-1] OP
            # delta(non-out arrays)``; lifting it as one corrupts the result.
            if src_name == out_name:
                ambiguous = True
                break
            delta_edge = e
        if ambiguous or carry_edge is None or scan_stride is None:
            continue
        # v1/v2 must have a data delta edge; v3 has a literal delta instead.
        if delta_edge is None and literal_delta is None:
            continue
        return node, carry_edge, delta_edge, op, required(carry_anchor), scan_stride, literal_delta
    return None


def _tasklet_scan_op(node):
    """The associative ``ScanOp`` ``node`` applies, or ``None`` if it is not one of them."""
    update = scan_update(node) if isinstance(node, nodes.Tasklet) else None
    return None if update is None else update.op


def _is_pure_copy_tasklet(node) -> bool:
    """Whether ``node`` just forwards its single input (``__out = __in``)."""
    if not isinstance(node, nodes.Tasklet) or node.code.language != dtypes.Language.Python:
        return False
    try:
        tree = ast.parse((node.code.as_string or "").strip())
    except SyntaxError:
        return False
    return (
        len(tree.body) == 1
        and isinstance(tree.body[0], ast.Assign)
        and len(tree.body[0].targets) == 1
        and isinstance(tree.body[0].value, ast.Name)
    )


def _chain_to_store(state: SDFGState, tasklet, write_edge):
    """The nodes strictly between ``tasklet`` and the carrier store, or ``None`` if it never gets there."""
    forward: dict = {}
    stack = [tasklet]
    while stack:
        cur = stack.pop()
        if id(cur) in forward:
            continue
        forward[id(cur)] = cur
        stack.extend(e.dst for e in state.out_edges(cur) if e.data is not None and not e.data.is_empty())
    if id(write_edge.src) not in forward:
        return None
    chain: dict = {}
    stack = [write_edge.src]
    while stack:
        cur = stack.pop()
        if id(cur) in chain or cur is tasklet:
            continue
        chain[id(cur)] = cur
        for e in state.in_edges(cur):
            if e.data is not None and not e.data.is_empty() and id(e.src) in forward:
                stack.append(e.src)
    return list(chain.values())


def _transient_is_a_wire(state: SDFGState, node: nodes.AccessNode) -> bool:
    """Whether a transient only forwards one value with a single reader."""
    desc = state.sdfg.arrays.get(node.data)
    return (
        desc is not None
        and desc.transient
        and state.out_degree(node) == 1
        and not any(n.data == node.data and n is not node for n in state.data_nodes())
        and not _acc_used_outside_body(state.sdfg, node.data, state)
    )


def _stores_scan_result(state: SDFGState, write_edge, tasklet, op) -> bool:
    """Whether the stored value is the scan update under the same op; post-processing the update is a linear recurrence, not a scan."""
    chain = _chain_to_store(state, tasklet, write_edge)
    if chain is None:
        return False
    for node in chain:
        if isinstance(node, nodes.AccessNode):
            if not _transient_is_a_wire(state, node):
                return False
        elif not _is_pure_copy_tasklet(node) and _tasklet_scan_op(node) is not op:
            return False
    return True


def _resolve_input(state: SDFGState, edge):
    """Source access of a tasklet input, walked back through transient copies/slices."""
    cur = edge
    real_subset = cur.data.subset if cur.data is not None else None
    seen = set()
    while True:
        if id(cur) in seen:
            return None, None
        seen.add(id(cur))
        src = cur.src
        if isinstance(src, nodes.MapEntry):
            src_conn = cur.src_conn
            if not src_conn or not src_conn.startswith("OUT_"):
                return None, None
            in_conn = "IN_" + src_conn[len("OUT_") :]
            outer_edges = [e for e in state.in_edges(src) if e.dst_conn == in_conn]
            if len(outer_edges) != 1:
                return None, None
            cur = outer_edges[0]
            continue
        if not isinstance(src, nodes.AccessNode):
            return None, None
        desc = state.sdfg.arrays.get(src.data)
        if desc is None:
            return None, None
        if not desc.transient:
            return src.data, real_subset
        if state.in_degree(src) != 1 or state.out_degree(src) != 1:
            return None, None
        pred = state.in_edges(src)[0]
        if pred.data is None or pred.data.subset is None:
            return None, None
        # A cross-array copy memlet names one side in ``data`` and holds the other in
        # ``other_subset``; when it names this (destination) node, the source position --
        # the one being walked back to -- is in ``other_subset``, not ``subset``.
        if pred.data.data == src.data and pred.data.other_subset is not None:
            real_subset = pred.data.other_subset
        else:
            real_subset = pred.data.subset
        cur = pred


def _subset_uses(subset: subsets.Subset, loop_var: str) -> bool:
    """``True`` if any bound of ``subset`` mentions ``loop_var``."""
    if subset is None:
        return False
    loop_var_sym = symbolic.pystr_to_symbolic(loop_var)
    for fs in subset.free_symbols:
        if symbolic.pystr_to_symbolic(str(fs)) == loop_var_sym:
            return True
    return False


def carrier_reads_admissible(
    state: SDFGState, out_name: str, loop_var: str, scan_axis: int, write_others, k_w, k_r, write_coef, k_r2=None
) -> bool:
    """Carrier reads are only the one-step carry (plus reverse-sweep head) the rewrite routes."""
    for node in state.data_nodes():
        if node.data != out_name:
            continue
        for edge in state.out_edges(node):
            if edge.data is None or edge.data.is_empty():
                continue
            subset = edge.data.subset if edge.data.data == out_name else edge.data.other_subset
            r_axis, k, r_others, r_coef = classify_subset(subset, loop_var)
            if r_axis != scan_axis or r_coef != write_coef or not _same_other_indices(r_others, write_others):
                continue
            if all(symbolic.simplify(k - at) != 0 for at in (k_w, k_r, k_r2) if at is not None):
                return False
    return True


def _same_other_indices(a, b) -> bool:
    """Compare two ``[(axis, expr), ...]`` lists for exact symbolic equality."""
    if len(a) != len(b):
        return False
    for (ax_a, ex_a), (ax_b, ex_b) in zip(a, b):
        if ax_a != ax_b or symbolic.simplify(ex_a - ex_b) != 0:
            return False
    return True


def _in_conditional_branch(state: SDFGState) -> bool:
    """``True`` iff the parent chain of ``state`` includes a ``ConditionalBlock``."""
    cur = state.parent_graph
    while cur is not None:
        if isinstance(cur, ConditionalBlock):
            return True
        cur = cur.parent_graph
    return False


def _masked_update_within(state: SDFGState, loop: LoopRegion) -> bool:
    """Whether a ConditionalBlock sits between the body state and the loop (masked update)."""
    cur = state.parent_graph
    while cur is not None and cur is not loop:
        if isinstance(cur, ConditionalBlock):
            return True
        cur = cur.parent_graph
    return False


def _masked_scan_has_known_identity(info: "_Scan", sdfg: SDFG) -> bool:
    """Masked scan is liftable only if its op has a known identity for zero-fill."""
    if not _in_conditional_branch(info.body_state):
        return True
    return fold_identity(info.op, sdfg.arrays[info.out_name].dtype) is not None


def _emit_delta_buf_zero_init(
    parent: ControlFlowRegion, loop: LoopRegion, sdfg: SDFG, delta_buf: str, trip: Any, op, dtype: dtypes.typeclass
):
    """Pre-zero the delta buffer so skipped masked iterations contribute the identity."""

    init_val = fold_identity(op, dtype)
    assert init_val is not None, "caller must refuse the lift when the identity is unknown"
    s_init = parent.add_state(loop.label + "_delta_init")
    pre_edges = list(parent.in_edges(loop))
    for e in pre_edges:
        parent.remove_edge(e)
        parent.add_edge(e.src, s_init, e.data)
    parent.add_edge(s_init, loop, dace.InterstateEdge())
    s_init.add_mapped_tasklet(
        s_init.label + "_t",
        {"_di": f"0:{trip}"},
        {},
        f"_o = {init_val}",
        {"_o": mm.Memlet(data=delta_buf, subset=subsets.Range([("_di", "_di", 1)]))},
        external_edges=True,
    )


class ScanSource(NamedTuple):
    """The container a scan reads its input from directly, and the span it reads."""

    name: str
    subset: subsets.Range


def direct_scan_source(loop: LoopRegion, info: _Scan, sdfg: SDFG) -> ScanSource | None:
    """In-place scan input when the delta is a plain read of an array the loop never writes."""
    if info.literal_delta is not None or info.delta_in_conn is None or info.inner_loop is not None:
        return None
    if _in_conditional_branch(info.body_state):
        return None
    state, tasklet = info.body_state, required(info.scan_update_tasklet)
    delta_edges = [e for e in state.in_edges(tasklet) if e.dst_conn == info.delta_in_conn]
    chain = _collect_output_chain(state, tasklet, info.out_conn)
    if len(delta_edges) != 1 or not chain or chain[-1] is not _find_carried_write_an(state, info.out_name):
        return None
    source = delta_edges[0].src
    if isinstance(source, nodes.AccessNode) and state.in_degree(source) == 0:
        # A plain read of a container, transient or not (a scalar-expanded ``s`` the loop only reads).
        name, subset = source.data, delta_edges[0].data.subset
    else:
        name, subset = _resolve_input(state, delta_edges[0])
    if name is None or name == info.out_name or subset is None:
        return None
    desc = sdfg.arrays[name]
    if type(desc) is not data.Array or desc.may_alias or block_writes(loop, name):
        return None
    if any(step != 1 or symbolic.simplify(begin - end) != 0 for begin, end, step in subset.ranges):
        return None
    # the loop variable as each index spells it: symbol identity includes the dtype
    loop_vars = [
        [sym for sym in symbolic.pystr_to_symbolic(begin).free_symbols if str(sym) == loop.loop_variable]
        for begin, _, _ in subset.ranges
    ]
    axes = [axis for axis, found in enumerate(loop_vars) if found]
    if len(axes) != 1 or len(loop_vars[axes[0]]) != 1 or desc.strides[axes[0]] != 1:
        return None
    axis = axes[0]
    offset = symbolic.simplify(subset.ranges[axis][0] - loop_vars[axis][0])
    if any(str(sym) == loop.loop_variable for sym in offset.free_symbols):
        return None
    ranges = list(subset.ranges)
    ranges[axis] = (symbolic.simplify(info.iter_start + offset), symbolic.simplify(info.iter_end + offset), 1)
    return ScanSource(name, subsets.Range(ranges))


def rewrite_scan_loop(
    parent: ControlFlowRegion, loop: LoopRegion, info: _Scan, sdfg: SDFG, per_class_seeds: bool = True
):
    """Rewrite the loop into delta-build plus Scan plus seed-add; seeds fold into delta heads for reverse/strided seeds."""
    if info.inner_loop is not None:
        _rewrite_nested(parent, loop, info, sdfg)
        return

    out_desc = sdfg.arrays[info.out_name]
    trip = _trip(info.iter_start, info.iter_end, SymbolResolver().facts_at(parent))
    source = direct_scan_source(loop, info, sdfg) if _can_emit_direct_write(info, out_desc) else None
    if source is not None and (info.scan_stride == 1 or per_class_seeds):
        state = info.body_state
        _disconnect_carry_chain(state, required(info.scan_update_tasklet), info.carry_in_conn, info.carry_anchor)
        _drop_carried_write(state, required(_find_carried_write_an(state, info.out_name)))
        s_scan = parent.add_state(loop.label + "_scan")
        for e in list(parent.out_edges(loop)):
            parent.remove_edge(e)
            parent.add_edge(s_scan, e.dst, e.data)
        parent.add_edge(loop, s_scan, dace.InterstateEdge())
        emit_direct_write_scan(s_scan, sdfg, info, source, trip, seeds_in_place=True)
        return
    delta_buf, _ = sdfg.add_array(
        f"{_DELTA_BUF_PREFIX}{info.out_name}", [trip], out_desc.dtype, transient=True, find_new_name=True
    )

    # If the matched scan-update lives inside a ``ConditionalBlock`` branch,
    # sibling branches that skip the delta computation leave their iteration's
    # ``delta_buf[i]`` uninitialised. Pre-zero ``delta_buf`` so those iterations
    # contribute the identity element. Cheap (one Map over the iter range) and
    # only emitted when actually needed.
    if _in_conditional_branch(info.body_state):
        _emit_delta_buf_zero_init(parent, loop, sdfg, delta_buf, trip, info.op, out_desc.dtype)

    _mutate_body_to_delta_buffer(info, delta_buf)

    # Sibling branches of the matched scan-update (the ``else: out[i] = out[i-1]``
    # hold of a masked prefix scan) still carry a live recurrence write to ``out``.
    # Neutralise them so the loop body is a pure delta-build (the pre-zeroed
    # ``delta_buf`` already supplies the op identity for skipped iterations).
    if _in_conditional_branch(info.body_state):
        _mutate_sibling_branches_to_zero_delta(info, sdfg)

    out_edges = list(parent.out_edges(loop))
    s_scan = parent.add_state(loop.label + "_scan")
    parent.add_edge(loop, s_scan, dace.InterstateEdge())

    # Folding each residue class's seed into that class's delta HEAD before the scan
    # runs makes the apply a plain copy rather than a seed-add. This is what keeps the
    # lift BIT-EXACT: a seed-add computes ``seed OP (d0 OP d1 OP ...)`` whereas the
    # sequential loop computes ``((seed OP d0) OP d1) OP ...``, and for floating-point
    # ``+`` / ``*`` those two associations differ in the last ulp. Folding the seed in
    # makes the libnode's own left-to-right class walk reproduce the sequential order
    # exactly. Used by REVERSE iteration always, and by the FORWARD direct write when
    # the stride is > 1: the ``Scan`` libnode's ``_scan_init`` connector is
    # single-valued and unsupported with ``stride > 1``, while a residue-class scan
    # needs one seed PER CLASS. The fold Map is only ``min(stride, trip)`` wide, so it
    # costs O(number of classes), not another pass over the whole range.
    direct = _can_emit_direct_write(info, out_desc)
    if info.coef == -1 or (direct and info.scan_stride != 1):
        s_fold = parent.add_state(loop.label + "_scan_seed_fold")
        for e in list(parent.in_edges(s_scan)):
            parent.remove_edge(e)
            parent.add_edge(e.src, s_fold, e.data)
        parent.add_edge(s_fold, s_scan, dace.InterstateEdge())
        _emit_seed_fold(s_fold, sdfg, info, delta_buf, trip)

    if direct:
        for e in out_edges:
            parent.remove_edge(e)
            parent.add_edge(s_scan, e.dst, e.data)
        emit_direct_write_scan(
            s_scan, sdfg, info, ScanSource(delta_buf, subsets.Range([(0, trip - 1, 1)])), trip, False
        )
    else:
        scan_buf, _ = sdfg.add_array(
            f"{_SCAN_BUF_PREFIX}{info.out_name}", [trip], out_desc.dtype, transient=True, find_new_name=True
        )
        s_apply = parent.add_state(loop.label + "_scan_apply")
        parent.add_edge(s_scan, s_apply, dace.InterstateEdge())
        for e in out_edges:
            parent.remove_edge(e)
            parent.add_edge(s_apply, e.dst, e.data)
        _emit_scan(s_scan, sdfg, info, delta_buf, scan_buf, trip)
        _emit_seed_add(s_apply, sdfg, info, scan_buf, trip)


def _is_multi_slot(matched: list[_Scan]) -> bool:
    """Whether several matches write distinct constant slots of one carrier."""
    per_array: dict[str, int] = {}
    for s in matched:
        per_array[s.out_name] = per_array.get(s.out_name, 0) + 1
    return any(c > 1 for c in per_array.values())


def _multi_slot_liftable(matched: list[_Scan]) -> bool:
    """Whether every slot of a multi-slot match lifts under the same shape."""
    return all(s.coef == 1 and s.inner_loop is None and s.scan_stride == 1 for s in matched)


def _rewrite_multi_slot(parent: ControlFlowRegion, loop: LoopRegion, matched: list[_Scan], sdfg: SDFG):
    """One delta-build Scan plus seed-add per independent slot sharing the loop body."""

    out_name = matched[0].out_name
    out_desc = sdfg.arrays[out_name]
    trip = _trip(matched[0].iter_start, matched[0].iter_end, SymbolResolver().facts_at(parent))

    slots: list[tuple] = []
    for info in matched:
        # This slot's own write AN: walk forward from its scan-update tasklet
        # (ambiguity-free) rather than the by-name lookup.
        chain = _collect_output_chain(info.body_state, info.scan_update_tasklet, info.out_conn)
        write_an = chain[-1] if chain else None
        delta_buf, _ = sdfg.add_array(
            f"{_DELTA_BUF_PREFIX}{out_name}", [trip], out_desc.dtype, transient=True, find_new_name=True
        )
        _mutate_body_to_delta_buffer(info, delta_buf, write_an=write_an)
        slots.append((info, delta_buf))

    # The loop body is now a pure delta-build (no carry) -- a follow-up LoopToMap
    # lifts it. All slots that share a combining op ride ONE multi-chain ``Scan``
    # (one OpenMP region for the whole group); a mixed-op slot set splits into one
    # group per op, never into a sequential fallback.
    out_edges = list(parent.out_edges(loop))
    groups: dict[ScanOp, list[tuple]] = {}
    for info, delta_buf in slots:
        groups.setdefault(info.op, []).append((info, delta_buf))
    prev: ControlFlowBlock = loop
    for group in groups.values():
        s_scan = parent.add_state(loop.label + "_scan")
        parent.add_edge(prev, s_scan, dace.InterstateEdge())
        _emit_multi_chain_scan(s_scan, sdfg, group, trip)
        prev = s_scan
    for e in out_edges:
        parent.remove_edge(e)
        parent.add_edge(prev, e.dst, e.data)


def _rewrite_nested(parent: ControlFlowRegion, loop: LoopRegion, info: _Scan, sdfg: SDFG):
    """Vector rewrite: 2-D delta buffer with a Map over the inner axis wrapping the Scan."""

    inner = required(info.inner_loop)
    inner_var = inner.loop_variable
    inner_start = loop_analysis.get_init_assignment(inner)
    inner_end = loop_analysis.get_loop_end(inner)
    inner_stride = loop_analysis.get_loop_stride(inner)
    if inner_start is None or inner_end is None or inner_stride is None or inner_stride != 1:
        return
    inner_size = symbolic.simplify(as_expr(inner_end) - as_expr(inner_start) + 1)

    out_desc = sdfg.arrays[info.out_name]
    trip = _trip(info.iter_start, info.iter_end, SymbolResolver().facts_at(parent))
    # Layout: ``[trip, inner_size]`` -- the natural carrier-matching shape (outer
    # axis first, inner axis second). The single ``Scan`` libnode handles all
    # ``inner_size`` independent per-column prefix sums via its ``stride`` property
    # (``stride = inner_size``, residue-class scan): elements ``buf[i, j]`` and
    # ``buf[i + 1, j]`` are exactly ``inner_size`` positions apart in memory, so
    # the libnode treats them as adjacent in the j-th stream of an
    # ``inner_size``-way interleaved scan. No transpose needed.
    delta_buf, _ = sdfg.add_array(
        f"{_DELTA_BUF_PREFIX}{info.out_name}", [trip, inner_size], out_desc.dtype, transient=True, find_new_name=True
    )
    scan_buf, _ = sdfg.add_array(
        f"{_SCAN_BUF_PREFIX}{info.out_name}", [trip, inner_size], out_desc.dtype, transient=True, find_new_name=True
    )

    _mutate_body_to_delta_buffer(info, delta_buf, inner_start=inner_start)

    out_edges = list(parent.out_edges(loop))
    s_scan = parent.add_state(loop.label + "_scan")
    s_apply = parent.add_state(loop.label + "_scan_apply")
    parent.add_edge(loop, s_scan, dace.InterstateEdge())
    parent.add_edge(s_scan, s_apply, dace.InterstateEdge())
    for e in out_edges:
        parent.remove_edge(e)
        parent.add_edge(s_apply, e.dst, e.data)

    _emit_scan_nested(s_scan, sdfg, info, delta_buf, scan_buf, trip, inner_var, inner_start, inner_end)
    _emit_seed_add_nested(s_apply, sdfg, info, scan_buf, trip, inner_var, inner_start, inner_end)


def _nested_axis_kinds(info: _Scan, inner_var: str):
    """Scan versus inner-map axes of a nested carrier subset."""
    inner_sym = symbolic.pystr_to_symbolic(inner_var)
    inner_axis_idx = None
    const_axes = []
    for axis_idx, expr in info.other_indices:
        try:
            is_inner = bool(symbolic.simplify(as_expr(symbolic.pystr_to_symbolic(str(expr))) - as_expr(inner_sym)) == 0)
        except Exception:
            is_inner = False
        if is_inner:
            inner_axis_idx = axis_idx
        else:
            const_axes.append((axis_idx, expr))
    return inner_axis_idx, const_axes


def nested_carrier_subset(
    desc: data.Array,
    info: _Scan,
    scan_lo: Any,
    inner_var: str,
    inner_start: Any,
    scan_hi: Any = None,
    inner_end: Any = None,
) -> subsets.Range:
    """Build an N-dim subset for a nested carrier on ``scan_axis`` and ``inner_var`` (point or range)."""
    inner_axis_idx, const_axes = _nested_axis_kinds(info, inner_var)
    const_map = dict(const_axes)
    rng = []
    for axis_idx in range(len(desc.shape)):
        if axis_idx == info.scan_axis:
            rng.append((scan_lo, scan_lo if scan_hi is None else scan_hi, 1))
        elif axis_idx == inner_axis_idx:
            rng.append((inner_start, inner_start if inner_end is None else inner_end, 1))
        else:
            ex = const_map[axis_idx]
            rng.append((ex, ex, 1))
    return subsets.Range(rng)


def _emit_scan_nested(
    state: SDFGState,
    sdfg: SDFG,
    info: _Scan,
    delta_buf: str,
    scan_buf: str,
    trip: Any,
    inner_var: str,
    inner_start: Any,
    inner_end: Any,
):
    """Scan over the full [trip, inner] buffer with stride scaled by the inner width."""
    inner_size = symbolic.simplify(as_expr(inner_end) - as_expr(inner_start) + 1)
    delta_read = state.add_read(delta_buf)
    scan_write = state.add_write(scan_buf)
    node = Scan(name=f"{state.label}_op", op=info.op, exclusive=False)
    node.stride = symbolic.simplify(info.scan_stride * inner_size)
    state.add_node(node)
    state.add_edge(
        delta_read,
        None,
        node,
        INPUT_CONNECTOR_NAME,
        mm.Memlet(data=delta_buf, subset=subsets.Range([(0, trip - 1, 1), (0, inner_size - 1, 1)])),
    )
    state.add_edge(
        node,
        OUTPUT_CONNECTOR_NAME,
        scan_write,
        None,
        mm.Memlet(data=scan_buf, subset=subsets.Range([(0, trip - 1, 1), (0, inner_size - 1, 1)])),
    )


def _emit_seed_add_nested(
    state: SDFGState,
    sdfg: SDFG,
    info: _Scan,
    scan_buf: str,
    trip: Any,
    inner_var: str,
    inner_start: Any,
    inner_end: Any,
):
    """2-D seed-add Map writing the scan result back to the carrier."""
    map_i = f"_seed_i_{info.out_name}"
    map_j = f"_seed_j_{info.out_name}"
    while map_i in sdfg.symbols:
        map_i += "_"
    while map_j in sdfg.symbols or map_j == map_i:
        map_j += "_"

    out_desc = sdfg.arrays[info.out_name]
    seed_axis_expr = symbolic.simplify(info.iter_start + info.k_r)
    write_axis_expr = symbolic.simplify(info.iter_start + info.k_w + symbolic.pystr_to_symbolic(map_i))
    buf_j_local = symbolic.simplify(symbolic.pystr_to_symbolic(map_j) - inner_start)
    map_j_sym = symbolic.pystr_to_symbolic(map_j)
    state.add_mapped_tasklet(
        f"{state.label}_apply",
        {map_i: subsets.Range([(0, trip - 1, 1)]), map_j: subsets.Range([(inner_start, inner_end, 1)])},
        {
            "_seed": mm.Memlet(
                data=info.out_name,
                subset=nested_carrier_subset(out_desc, info, seed_axis_expr, inner_var, map_j_sym),
            ),
            "_delta": mm.Memlet(
                data=scan_buf, subset=subsets.Range([(map_i, map_i, 1), (buf_j_local, buf_j_local, 1)])
            ),
        },
        _scan_op_expression(info.op),
        {
            "_o": mm.Memlet(
                data=info.out_name,
                subset=nested_carrier_subset(out_desc, info, write_axis_expr, inner_var, map_j_sym),
            )
        },
        external_edges=True,
    )


def _scan_op_expression(op: ScanOp, lhs: str = "_o", first: str = "_seed", second: str = "_delta") -> str:
    """Render a ``ScanOp`` as a Python tasklet assignment combining ``first`` and ``second``."""
    templates = {
        ScanOp.SUM: f"{lhs} = {first} + {second}",
        ScanOp.PRODUCT: f"{lhs} = {first} * {second}",
        ScanOp.MAX: f"{lhs} = max({first}, {second})",
        ScanOp.MIN: f"{lhs} = min({first}, {second})",
    }
    if op not in templates:
        raise ValueError(f"Unsupported ScanOp: {op}")
    return templates[op]


def _can_emit_direct_write(info: _Scan, out_desc) -> bool:
    """Whether the scan can write straight into the output without a transient or seed-add Map."""
    return len(out_desc.shape) == 1 and not info.other_indices and info.coef == 1


def emit_direct_write_scan(
    state: SDFGState, sdfg: SDFG, info: _Scan, source: ScanSource, trip: Any, seeds_in_place: bool
):
    """1-D direct-write Scan reading its source in place and storing into the output range."""
    out_desc = sdfg.arrays[info.out_name]
    write_start = symbolic.simplify(info.iter_start + info.k_w)
    write_end = symbolic.simplify(write_start + trip - 1)

    delta_read = state.add_read(source.name)
    out_write = state.add_write(info.out_name)
    node = Scan(name=f"{state.label}_op", op=info.op, exclusive=False)
    node.stride = info.scan_stride
    state.add_node(node)

    if info.scan_stride == 1:
        seed_name, _ = sdfg.add_scalar(
            f"{_SEED_SCALAR_PREFIX}{info.out_name}", out_desc.dtype, transient=True, find_new_name=True
        )
        seed_axis_expr = symbolic.simplify(info.iter_start + info.k_r)
        out_seed_read = state.add_read(info.out_name)
        seed_an = state.add_access(seed_name)
        node.add_in_connector(INIT_CONNECTOR_NAME)
        state.add_edge(
            out_seed_read,
            None,
            seed_an,
            None,
            mm.Memlet(
                data=info.out_name,
                subset=subsets.Range([(seed_axis_expr, seed_axis_expr, 1)]),
                other_subset=subsets.Range([(0, 0, 1)]),
            ),
        )
        state.add_edge(
            seed_an, None, node, INIT_CONNECTOR_NAME, mm.Memlet(data=seed_name, subset=subsets.Range([(0, 0, 1)]))
        )
    elif seeds_in_place:
        seeds_start = symbolic.simplify(info.iter_start + info.k_r)
        node.add_in_connector(INIT_CONNECTOR_NAME)
        state.add_edge(
            state.add_read(info.out_name),
            None,
            node,
            INIT_CONNECTOR_NAME,
            mm.Memlet(data=info.out_name, subset=subsets.Range([(seeds_start, write_start - 1, 1)])),
        )
    state.add_edge(
        delta_read, None, node, INPUT_CONNECTOR_NAME, mm.Memlet(data=source.name, subset=copy.deepcopy(source.subset))
    )
    state.add_edge(
        node,
        OUTPUT_CONNECTOR_NAME,
        out_write,
        None,
        mm.Memlet(data=info.out_name, subset=subsets.Range([(write_start, write_end, 1)])),
    )


def _mutate_body_to_delta_buffer(
    info: _Scan, delta_buf: str, write_an: nodes.AccessNode | None = None, inner_start: Any = None
) -> None:
    """Retarget body carrier writes to per-iteration delta slots."""
    state = info.body_state
    tasklet = required(info.scan_update_tasklet)

    # 1. Sever the carry input chain (orphan transients pruned).
    _disconnect_carry_chain(state, tasklet, info.carry_in_conn, info.carry_anchor)

    # 2. The scan-update tasklet becomes a passthrough emitting the delta.
    if info.literal_delta is not None:
        tasklet.code.as_string = f"{info.out_conn} = {info.literal_delta}"
    else:
        tasklet.code.as_string = f"{info.out_conn} = {info.delta_in_conn}"

    # 3. Locate the body's final write edge to ``out`` and re-route it to ``delta_buf``.
    if write_an is None:
        write_an = _find_carried_write_an(state, info.out_name)
    if write_an is None:
        return  # Nothing to re-route (defensive; matcher already established the write).
    final_write_edges = list(state.in_edges(write_an))
    if len(final_write_edges) != 1:
        return
    final_edge = final_write_edges[0]
    state.remove_edge(final_edge)
    if inner_start is not None:
        inner_region = state.parent_graph
        outer_loop = inner_region.parent_graph
        assert isinstance(inner_region, LoopRegion) and isinstance(outer_loop, LoopRegion)
        outer_var = outer_loop.loop_variable
        inner_var = inner_region.loop_variable
        outer_idx = symbolic.simplify(symbolic.pystr_to_symbolic(outer_var) - info.iter_start)
        inner_idx = symbolic.simplify(symbolic.pystr_to_symbolic(inner_var) - inner_start)
        buf_subset = subsets.Range([(outer_idx, outer_idx, 1), (inner_idx, inner_idx, 1)])
    else:
        cur = info.body_state.parent_graph
        while cur is not None and not (isinstance(cur, LoopRegion) and cur.loop_variable):
            cur = cur.parent_graph
        if cur is None:
            return
        assert isinstance(cur, LoopRegion)
        idx_expr = symbolic.simplify(symbolic.pystr_to_symbolic(cur.loop_variable) - info.iter_start)
        buf_subset = subsets.Range([(idx_expr, idx_expr, 1)])
    buf_an = state.add_write(delta_buf)
    state.add_edge(
        final_edge.src,
        final_edge.src_conn,
        buf_an,
        None,
        mm.Memlet(data=delta_buf, subset=buf_subset),
    )
    if state.degree(write_an) == 0:
        state.remove_node(write_an)


def _mutate_sibling_branches_to_zero_delta(info: _Scan, sdfg: SDFG):
    """Neutralize hold branches so the body is a pure delta-build; zero-fill supplies the identity."""
    # The masked conditional is nested INSIDE the scan loop body (loop -> ... ->
    # ConditionalBlock -> branch -> body_state), so walking up from body_state we
    # hit the ConditionalBlock BEFORE the enclosing scan LoopRegion. If we hit the
    # loop first, any ConditionalBlock above it is a WRAPPER (e.g. the symbolic-
    # stride ``if K>=1: scan else: seq`` specialization) whose sibling is the
    # sequential fallback -- neutralising it would delete the fallback's real
    # recurrence write. Only descend into a conditional strictly below the loop.
    cond = _enclosing_masked_conditional(info.body_state)
    if cond is None:
        return
    for _cond_expr, branch in cond.branches:
        for state in branch.states():
            if state is info.body_state:
                continue
            write_an = _find_carried_write_an(state, info.out_name)
            if write_an is None:
                continue
            _drop_carried_write(state, write_an)


def prune_dead_producers(state: SDFGState, seeds: list[nodes.Node]) -> None:
    """Backward-prune producers in ``seeds`` that have no remaining consumers (keeping live non-transient writes)."""
    worklist = list(seeds)
    while worklist:
        cur = worklist.pop()
        if cur not in state.nodes() or state.out_degree(cur) != 0:
            continue
        if isinstance(cur, nodes.AccessNode):
            desc = state.sdfg.arrays.get(cur.data)
            if (desc is None or not desc.transient) and state.in_degree(cur) != 0:
                continue  # a live write to a non-transient array -- never drop
        elif not isinstance(cur, nodes.Tasklet):
            continue
        producers = [e.src for e in state.in_edges(cur)]
        for ie in list(state.in_edges(cur)):
            state.remove_edge(ie)
        state.remove_node(cur)
        worklist.extend(producers)


def _drop_carried_write(state: SDFGState, write_an: nodes.AccessNode) -> None:
    """Remove the carried write AccessNode ``write_an`` and backward-prune dead producers."""
    producers = [e.src for e in state.in_edges(write_an)]
    for ie in list(state.in_edges(write_an)):
        state.remove_edge(ie)
    if state.degree(write_an) == 0:
        state.remove_node(write_an)
    prune_dead_producers(state, producers)


def _find_carried_write_an(state: SDFGState, name: str) -> nodes.AccessNode | None:
    """Write access of a carrier in a state, else None."""
    found = None
    for n in state.data_nodes():
        if n.data != name or state.in_degree(n) == 0:
            continue
        if found is not None:
            return None
        found = n
    return found


def _disconnect_carry_chain(state: SDFGState, tasklet: nodes.Tasklet, conn: str, anchor: nodes.Node) -> None:
    """Remove the tasklet's carry-input edge and backward-prune the dead chain feeding it."""
    if conn in tasklet.in_connectors:
        for e in list(state.in_edges(tasklet)):
            if e.dst_conn == conn:
                state.remove_edge(e)
        tasklet.remove_in_connector(conn)
    prune_dead_producers(state, [anchor])


def _collect_output_chain(state: SDFGState, tasklet: nodes.Tasklet, out_conn: str) -> list[nodes.AccessNode]:
    """Transient chain from the update to the carrier store."""
    chain: list[nodes.AccessNode] = []
    cur: nodes.Node = tasklet
    cur_conn: str | None = out_conn
    while True:
        out_edges = [e for e in state.out_edges(cur) if e.src_conn == cur_conn]
        if len(out_edges) != 1:
            break
        e = out_edges[0]
        nxt = e.dst
        if not isinstance(nxt, nodes.AccessNode):
            break
        chain.append(nxt)
        desc = state.sdfg.arrays.get(nxt.data)
        if desc is not None and not desc.transient:
            break  # non-transient = the original ``out`` write target; stop after appending
        # Continue through transient intermediates.
        cur = nxt
        cur_conn = None
    return chain


def _emit_scan(state: SDFGState, sdfg: SDFG, info: _Scan, delta_buf: str, scan_buf: str, trip: Any):
    """Single Scan libnode over the delta buffer."""
    r = state.add_read(delta_buf)
    w = state.add_write(scan_buf)
    node = Scan(name=f"{state.label}_op", op=info.op, exclusive=False)
    node.stride = info.scan_stride
    state.add_node(node)
    state.add_edge(
        r, None, node, INPUT_CONNECTOR_NAME, mm.Memlet(data=delta_buf, subset=subsets.Range([(0, trip - 1, 1)]))
    )
    state.add_edge(
        node, OUTPUT_CONNECTOR_NAME, w, None, mm.Memlet(data=scan_buf, subset=subsets.Range([(0, trip - 1, 1)]))
    )


def _emit_seed_fold(state: SDFGState, sdfg: SDFG, info: _Scan, delta_buf: str, trip: Any):
    """Fold each residue class seed into its delta head so the scan reproduces sequential order bit-exactly."""
    _k = symbolic.pystr_to_symbolic("_k")
    out_desc = sdfg.arrays[info.out_name]
    if info.coef == -1:
        seed_axis_expr = symbolic.simplify(info.k_r - _k)
    else:
        seed_axis_expr = symbolic.simplify(info.iter_start + info.k_r + _k)
    seed_subset = _build_subset(out_desc, info.scan_axis, seed_axis_expr, info.other_indices)
    nclasses = symbolic.simplify(sympy.Min(info.scan_stride, trip))

    state.add_mapped_tasklet(
        f"{state.label}_tasklet",
        {"_k": f"0:{nclasses}"},
        {
            "__seed": mm.Memlet(data=info.out_name, subset=seed_subset),
            "__d": mm.Memlet(data=delta_buf, subset=subsets.Range([("_k", "_k", 1)])),
        },
        _scan_op_expression(info.op, "__o", "__seed", "__d"),
        {"__o": mm.Memlet(data=delta_buf, subset=subsets.Range([("_k", "_k", 1)]))},
        external_edges=True,
    )


def _emit_seed_add(state: SDFGState, sdfg: SDFG, info: _Scan, scan_buf: str, trip: Any):
    """Map writing out[start + k_w + i] as seed OP scan[i]."""
    out_desc = sdfg.arrays[info.out_name]
    _i = symbolic.pystr_to_symbolic("_i")
    if info.coef == -1:
        # Reverse iteration: ``k_w`` / ``k_r`` are array constants (positions at
        # iter 0), and the write goes to ``out[k_w - _i]`` (iter 0 writes the
        # highest array index, iter trip-1 the lowest). Every residue class's seed
        # was already folded into its delta head by :func:`_emit_seed_fold`
        # -- which is what makes the reverse lift bit-exact, and which fans the
        # seeds out per class rather than broadcasting one -- so ``scan_buf``
        # already holds the final values and the apply is a straight copy.
        write_axis_expr = symbolic.simplify(info.k_w - _i)
        state.add_mapped_tasklet(
            f"{state.label}_tasklet",
            {"_i": f"0:{trip}"},
            {"__v": mm.Memlet(data=scan_buf, subset=subsets.Range([("_i", "_i", 1)]))},
            "__o = __v",
            {
                "__o": mm.Memlet(
                    data=info.out_name,
                    subset=_build_subset(out_desc, info.scan_axis, write_axis_expr, info.other_indices),
                )
            },
            external_edges=True,
        )
        return
    if info.scan_stride == 1:
        seed_axis_expr = symbolic.simplify(info.iter_start + info.k_r)
        write_axis_expr = symbolic.simplify(info.iter_start + info.k_w) + _i
    else:
        class_idx = sympy.Mod(_i, info.scan_stride)
        seed_axis_expr = symbolic.simplify(info.iter_start + info.k_r + class_idx)
        write_axis_expr = symbolic.simplify(info.iter_start + info.k_w) + _i
    seed_subset = _build_subset(out_desc, info.scan_axis, seed_axis_expr, info.other_indices)
    write_subset = _build_subset(out_desc, info.scan_axis, write_axis_expr, info.other_indices)

    state.add_mapped_tasklet(
        f"{state.label}_tasklet",
        {"_i": f"0:{trip}"},
        {
            "__seed": mm.Memlet(data=info.out_name, subset=seed_subset),
            "__v": mm.Memlet(data=scan_buf, subset=subsets.Range([("_i", "_i", 1)])),
        },
        _scan_op_expression(info.op, "__o", "__seed", "__v"),
        {"__o": mm.Memlet(data=info.out_name, subset=write_subset)},
        external_edges=True,
    )


def _build_subset(desc: data.Array, scan_axis: int, scan_expr, other_indices: list[Any], scan_hi=None) -> subsets.Range:
    """Range subset over the scan axis with fixed off-axis indices."""
    other_map = dict(other_indices)
    rng = []
    for axis_idx in range(len(desc.shape)):
        if axis_idx == scan_axis:
            rng.append((scan_expr, scan_expr if scan_hi is None else scan_hi, 1))
        else:
            ex = other_map[axis_idx]
            rng.append((ex, ex, 1))
    return subsets.Range(rng)


def _emit_multi_chain_scan(state: SDFGState, sdfg: SDFG, group: list[tuple], trip: Any):
    """One multi-chain Scan for same-op slots sharing the body."""
    node = Scan(name=f"{state.label}_op", op=group[0][0].op, exclusive=False, chains=len(group))
    state.add_node(node)
    out_write = state.add_write(group[0][0].out_name)
    for chain, (info, delta_buf) in enumerate(group):
        out_desc = sdfg.arrays[info.out_name]
        write_start = symbolic.simplify(info.iter_start + info.k_w)
        seed_axis_expr = symbolic.simplify(info.iter_start + info.k_r)
        seed_name, _ = sdfg.add_scalar(
            f"{_SEED_SCALAR_PREFIX}{info.out_name}", out_desc.dtype, transient=True, find_new_name=True
        )
        seed_an = state.add_access(seed_name)
        node.add_in_connector(init_connector(chain))
        state.add_edge(
            state.add_read(info.out_name),
            None,
            seed_an,
            None,
            mm.Memlet(
                data=info.out_name,
                subset=_build_subset(out_desc, info.scan_axis, seed_axis_expr, info.other_indices),
                other_subset=subsets.Range([(0, 0, 1)]),
            ),
        )
        state.add_edge(
            seed_an, None, node, init_connector(chain), mm.Memlet(data=seed_name, subset=subsets.Range([(0, 0, 1)]))
        )
        state.add_edge(
            state.add_read(delta_buf),
            None,
            node,
            in_connector(chain),
            mm.Memlet(data=delta_buf, subset=subsets.Range([(0, trip - 1, 1)])),
        )
        state.add_edge(
            node,
            out_connector(chain),
            out_write,
            None,
            mm.Memlet(
                data=info.out_name,
                subset=_build_subset(
                    out_desc,
                    info.scan_axis,
                    write_start,
                    info.other_indices,
                    scan_hi=symbolic.simplify(write_start + trip - 1),
                ),
            ),
        )


def contiguous_scan_span(desc, scan_axis: int, other_indices, start, trip) -> subsets.Range | None:
    """[start, start + trip) run of a carrier the Scan can cover, else None."""
    if other_indices or len(desc.shape) != 1 or scan_axis != 0 or desc.strides[-1] != 1:
        return None
    return subsets.Range([(start, symbolic.simplify(start + trip - 1), 1)])


class _AffineScan(NamedTuple):
    """First- or second-order linear recurrence out[i+k_w] = c(i)*out[i+k_r] (+ c2*out[i+k_w-2]) + d(i), constant offsets only."""

    out_name: str
    body_state: SDFGState
    leaves: dict[str, Leaf]
    chain: list[Any]
    coef_code: str
    delta_code: str
    write_an: nodes.AccessNode
    write_edge: Any
    iter_start: Any
    iter_end: Any
    k_w: Any
    k_r: Any
    stride: Any
    #: Second order only (``op=LINEAR2``): the coefficient of ``out[i + k_w - 2]``.
    coef2_code: str | None = None
    #: A reverse sweep ``out[k_w - i] = c(i) * out[k_w + 1 - i] + d(i)``: the scan runs in iteration order into a
    #: buffer, which a map copies back reversed.
    reverse: bool = False
    #: The first-order linear-fractional recurrence (``op=MOEBIUS``): the denominator's constant
    #: ``q0``. ``coef_code`` / ``delta_code`` are then the numerator's ``p1`` / ``p0`` and ``coef2_code`` is ``q1``.
    den_code: str | None = None


def affine_wire_is_private(state: SDFGState, node: nodes.AccessNode, chain: list[Any]) -> bool:
    """Whether a chain transient orders nothing the rewrite drops."""
    if _transient_is_a_wire(state, node):
        return True
    twins = [n for n in state.data_nodes() if n.data == node.data]
    if len(twins) > 2 or not all(n in chain for n in twins) or _acc_used_outside_body(state.sdfg, node.data, state):
        return False
    # Each ordering edge out of the accumulator must lead to a pure read or the chain's end
    for edge in state.out_edges(node):
        target = edge.dst
        if not edge.data.is_empty():
            continue
        pure_read = isinstance(target, nodes.AccessNode) and all(e.data.is_empty() for e in state.in_edges(target))
        if target not in chain and not pure_read:
            return False
    return len(data_out_edges(state, node)) <= 1


def match_affine_scan(loop: LoopRegion, sdfg: SDFG) -> _AffineScan | None:
    """Match a 1-D first/second-order linear recurrence with constant offsets, else None."""
    if loop_analysis.get_loop_stride(loop) != 1:
        return None
    iter_start = loop_analysis.get_init_assignment(loop)
    iter_end = loop_analysis.get_loop_end(loop)
    if iter_start is None or iter_end is None:
        return None
    candidates = descend_to_content_state_candidates(loop)
    state, inner_loop = candidates[0] if candidates else (None, None)
    # An inner loop under the carry is the nested shape; the affine lowering has no vector form
    # yet, so it is left unmatched rather than matched and mis-emitted.
    if state is None or inner_loop is not None or _masked_update_within(state, loop):
        return None
    loop_var = loop.loop_variable
    carriers = _find_carried_arrays(state, sdfg, loop_var)
    if len(carriers) != 1:
        return None
    out_name = carriers[0]
    desc = sdfg.arrays.get(out_name)
    if not isinstance(desc, data.Array) or len(desc.shape) != 1:
        return None

    write_edge = _find_unique_write_edge(state, out_name)
    if write_edge is None or not isinstance(write_edge.dst, nodes.AccessNode):
        return None
    write_axis, k_w, write_others, write_coef = classify_subset(write_edge.data.subset, loop_var)
    if write_axis != 0 or write_coef not in (1, -1) or write_others:
        return None

    walked = value_walk(state, sdfg, write_edge, out_name, loop_var, k_w, 2, write_coef)
    if walked is None:
        return None
    expr, leaves, chain, carries, reads = walked
    split = split_recurrence(expr, carries, k_w, symbolic.simplify(iter_end - iter_start + 1))
    if split is None:
        return None
    coef_code, coef2_code, delta_code, k_r, den_code = split
    stride = symbolic.simplify(write_coef * (k_w - k_r))
    # A reverse sweep lifts at carry distance 1 and first order only
    if write_coef == -1 and (coef2_code is not None or stride != 1):
        return None
    k_r2 = symbolic.simplify(k_w - 2) if coef2_code is not None and den_code is None else None
    if not carrier_reads_admissible(state, out_name, loop_var, 0, [], k_w, k_r, write_coef, k_r2):
        return None
    if _read_survives_rewrite(loop, sdfg, {out_name}, reads):
        return None
    if not all(affine_wire_is_private(state, n, chain) for n in chain if isinstance(n, nodes.AccessNode)):
        return None
    return _AffineScan(
        out_name=out_name,
        body_state=state,
        leaves=leaves,
        chain=chain,
        coef_code=coef_code,
        delta_code=delta_code,
        write_an=write_edge.dst,
        write_edge=write_edge,
        iter_start=iter_start,
        iter_end=iter_end,
        k_w=k_w,
        k_r=k_r,
        stride=stride,
        coef2_code=coef2_code,
        reverse=write_coef == -1,
        den_code=den_code,
    )


def upstream(state: SDFGState, root: nodes.Node) -> OrderedSet:
    """``root`` with every node whose data reaches it in ``state``: along memlets, and along the ordering edge that
    joins the two nodes of one container a frontend split (:func:`split_access_writer`)."""
    found = OrderedSet([root])
    stack = [root]
    # Each node found, until none is new: its producers are found too
    while stack:
        # Producers of the popped node, ordering edges within one container excluded
        for edge in state.in_edges(stack.pop()):
            same = isinstance(edge.src, nodes.AccessNode) and isinstance(edge.dst, nodes.AccessNode)
            if edge.data.is_empty() and not (same and edge.src.data == edge.dst.data):
                continue
            if edge.src not in found:
                found.add(edge.src)
                stack.append(edge.src)
    return found


def carrier_slices(loop: LoopRegion, sdfg: SDFG) -> list[tuple[str, OrderedSet]] | None:
    """Body as one slice per carried array in dependency order."""
    state = loop.start_block
    if loop.number_of_nodes() != 1 or not isinstance(state, SDFGState):
        return None
    loop_var = loop.loop_variable
    carriers = _find_carried_arrays(state, sdfg, loop_var)
    if len(carriers) < 2:
        return None
    slices: dict[str, OrderedSet] = {}
    stores: dict[str, Any] = {}
    # Each carried array: its one store, and the nodes that store depends on
    for name in carriers:
        written = [e for n in state.data_nodes() if n.data == name for e in state.in_edges(n) if not e.data.is_empty()]
        edge = written[0] if len(written) == 1 else None
        axis, k_w, others, coef = (None, None, None, 0) if edge is None else classify_subset(edge.data.subset, loop_var)
        if axis != 0 or coef != 1 or others or len(sdfg.arrays[name].shape) != 1:
            return None
        slices[name], stores[name] = upstream(state, edge.dst), k_w
    covered = OrderedSet(n for part in slices.values() for n in part)
    if len(covered) != state.number_of_nodes():
        return None  # a node no store needs: a side effect the split would duplicate or drop
    # A carrier other slices read comes first
    order = sorted(carriers, key=lambda name: -sum(name in reads_of(slices[other]) for other in carriers))
    # Each carrier against each one ordered before it: no cycle, and only finished elements read
    for position, name in enumerate(order):
        # No earlier carrier reads this one
        for earlier in order[:position]:
            if name in reads_of(slices[earlier]):
                return None  # a cycle: each reads the other
        # This carrier reads only elements an earlier carrier already finished
        for earlier in order[:position]:
            if not reads_only_finished(state, slices[name], earlier, stores[earlier], loop_var):
                return None
    shared = [
        n.data
        for n in covered
        if isinstance(n, nodes.AccessNode) and is_written(state, n) and sum(n in p for p in slices.values()) > 1
    ]
    if any(not sdfg.arrays[d].transient or _acc_used_outside_body(sdfg, d, state) for d in shared):
        return None
    return [(name, slices[name]) for name in order]


def reads_of(part: OrderedSet) -> OrderedSet:
    return OrderedSet(n.data for n in part if isinstance(n, nodes.AccessNode))


def reads_only_finished(state: SDFGState, part: OrderedSet, name: str, k_w: Any, loop_var: str) -> bool:
    """Whether ``part`` reads ``name`` only at ``name[i + k]`` with constant ``k < k_w``: what earlier iterations
    stored, and so what the loop that runs first leaves there."""
    # Each read of ``name`` inside ``part``: its offset must be behind the store
    for node in part:
        if not isinstance(node, nodes.AccessNode) or node.data != name:
            continue
        # Each value read of the carrier inside its slice
        for edge in state.out_edges(node):
            if edge.data.is_empty() or edge.dst not in part:
                continue
            subset = edge.data.subset if edge.data.data == name else edge.data.other_subset
            axis, k, others, coef = classify_subset(subset, loop_var)
            behind = None if k is None else symbolic.simplify(k_w - k)
            if axis != 0 or coef != 1 or others or not isinstance(behind, (int, sympy.Integer)) or int(behind) < 1:
                return False
    return True


def attach_carrier_pieces(
    parent: ControlFlowRegion, loop: LoopRegion, sdfg: SDFG, slices: list[tuple[str, OrderedSet]]
) -> list[LoopRegion]:
    """Add to ``parent`` one copy of ``loop`` per slice, each keeping only that slice's nodes and computing its
    transients under names of its own, so that each is private to its loop."""
    position = {node: i for i, node in enumerate(loop.start_block.nodes())}
    pieces = []
    # Each slice, in dependence order: a copy of the loop keeping only that slice's nodes
    for name, part in slices:
        piece = copy.deepcopy(loop)
        kept = {position[n] for n in part}
        body = piece.start_block
        body.remove_nodes_from([n for i, n in enumerate(body.nodes()) if i not in kept])
        private = {}
        # Each transient the piece keeps: a fresh name for it
        for container in sorted({n.data for n in body.data_nodes() if sdfg.arrays[n.data].transient}):
            private[container] = sdfg.add_datadesc(container, copy.deepcopy(sdfg.arrays[container]), find_new_name=True)
        parent.add_node(piece, ensure_unique_name=True)
        body.replace_dict(private)
        pieces.append(piece)
    return pieces


def carrier_pieces_lift(parent: ControlFlowRegion, loop: LoopRegion, sdfg: SDFG) -> bool:
    """Whether every piece :func:`attach_carrier_pieces` would make of ``loop`` matches a scan, decided on a copy of
    the whole SDFG: the matcher reads facts and private names that exist only once the pieces are in the graph."""
    memo: dict[int, Any] = {}
    copy.deepcopy(sdfg.root_sdfg, memo)
    probe_sdfg, probe_parent, probe_loop = memo[id(sdfg)], memo[id(parent)], memo[id(loop)]
    slices = required(carrier_slices(probe_loop, probe_sdfg))
    facts = SymbolResolver().facts_at(probe_loop)
    for piece in attach_carrier_pieces(probe_parent, probe_loop, probe_sdfg, slices):
        match = match_affine_scan(piece, probe_sdfg)
        if match is None or carry_distance_kind(match.stride, facts) != "scan":
            return False
    return True


def lift_split_carriers(parent: ControlFlowRegion, loop: LoopRegion, sdfg: SDFG) -> int:
    """Split a loop of several carriers into one loop per carrier (:func:`carrier_slices`) and lift each to its
    scan; leave the loop as it was unless every piece lifts. Returns how many scans it made."""
    slices = carrier_slices(loop, sdfg)
    if slices is None or not carrier_pieces_lift(parent, loop, sdfg):
        return 0
    pieces = attach_carrier_pieces(parent, loop, sdfg, slices)
    matches = [required(match_affine_scan(piece, sdfg)) for piece in pieces]
    # The pieces take the loop's place: its in-edges to the first, its out-edges from the last, a chain between
    for edge in list(parent.in_edges(loop)):
        parent.add_edge(edge.src, pieces[0], edge.data)
    # The loop's out-edges leave from the last piece
    for edge in list(parent.out_edges(loop)):
        parent.add_edge(pieces[-1], edge.dst, edge.data)
    # Chain the pieces in order
    for first, second in zip(pieces, pieces[1:]):
        parent.add_edge(first, second, InterstateEdge())
    if parent.start_block is loop:
        parent.add_edge(parent.add_state(f"{loop.label}_split", is_start_block=True), pieces[0], InterstateEdge())
    parent.remove_node(loop)
    # Each piece, now a one-carrier loop, lifts to its own scan
    for piece, match in zip(pieces, matches):
        _lift_nonempty(parent, piece, sdfg, lambda region: rewrite_affine_scan(region, piece, match, sdfg))
    return len(pieces)


def rewrite_affine_scan(parent: ControlFlowRegion, loop: LoopRegion, info: _AffineScan, sdfg: SDFG):
    """Replace the loop with coefficient/delta builds plus an affine Scan over the carry distance."""
    out_desc = sdfg.arrays[info.out_name]
    trip = _trip(info.iter_start, info.iter_end, SymbolResolver().facts_at(parent))
    # An operand that is already a slice of an existing array is read where it lies; only a
    # COMPUTED one needs a buffer the body fills. See :func:`direct_operand`.
    direct_coef = direct_operand(info, info.coef_code, sdfg)
    direct_delta = direct_operand(info, info.delta_code, sdfg)
    delta_buf = (
        None
        if direct_delta
        else sdfg.add_array(
            f"{_DELTA_BUF_PREFIX}{info.out_name}", [trip], out_desc.dtype, transient=True, find_new_name=True
        )[0]
    )
    coef_buf = (
        None
        if direct_coef
        else sdfg.add_array(
            f"{_COEF_BUF_PREFIX}{info.out_name}", [trip], out_desc.dtype, transient=True, find_new_name=True
        )[0]
    )
    direct_coef2 = None if info.coef2_code is None else direct_operand(info, info.coef2_code, sdfg)
    coef2_buf = (
        None
        if info.coef2_code is None or direct_coef2
        else sdfg.add_array(
            f"{_COEF_BUF_PREFIX}{info.out_name}_2", [trip], out_desc.dtype, transient=True, find_new_name=True
        )[0]
    )
    direct_den = None if info.den_code is None else direct_operand(info, info.den_code, sdfg)
    den_buf = (
        None
        if info.den_code is None or direct_den
        else sdfg.add_array(
            f"{_COEF_BUF_PREFIX}{info.out_name}_den", [trip], out_desc.dtype, transient=True, find_new_name=True
        )[0]
    )
    mutate_body_to_affine_buffers(info, delta_buf, coef_buf, coef2_buf, den_buf)

    out_edges = list(parent.out_edges(loop))
    s_scan = parent.add_state(loop.label + "_affine_scan")
    parent.add_edge(loop, s_scan, InterstateEdge())
    for e in out_edges:
        parent.remove_edge(e)
        parent.add_edge(s_scan, e.dst, e.data)
    emit_affine_scan(
        s_scan,
        sdfg,
        info,
        delta_buf,
        coef_buf,
        trip,
        direct_delta,
        direct_coef,
        (coef2_buf, direct_coef2),
        (den_buf, direct_den),
    )


def emit_affine_build_tasklet(state: SDFGState, info: _AffineScan, label: str, code: str, buf: str, idx: Any) -> None:
    """Tasklet materializing one affine coefficient or delta value."""
    used = {str(sym) for sym in symbolic.pystr_to_symbolic(code).free_symbols} & set(info.leaves.keys())
    out_conn = "__out"
    tasklet = state.add_tasklet(
        label,
        inputs=dict.fromkeys(sorted(used)),
        outputs={out_conn: None},
        code=f"{out_conn} = {code}",
        language=dtypes.Language.Python,
    )
    for name in sorted(used):
        leaf = info.leaves[name]
        # The recorded read is usually a copy INTO a scalar transient, so it carries an
        # ``other_subset`` naming that scalar. The rebuilt edge lands on a tasklet connector
        # instead, so only the array side survives -- and it has to be taken from whichever end
        # of the original memlet actually names the array.
        subset = leaf.memlet.subset if leaf.memlet.data == leaf.node.data else leaf.memlet.other_subset
        assert subset is not None, "matcher proved the array side names one element"
        state.add_edge(
            leaf.node, leaf.conn, tasklet, name, mm.Memlet(data=leaf.node.data, subset=copy.deepcopy(subset))
        )
    state.add_edge(
        tasklet, out_conn, state.add_write(buf), None, mm.Memlet(data=buf, subset=subsets.Range([(idx, idx, 1)]))
    )


def direct_operand(info: "_AffineScan", code: str, sdfg: SDFG) -> tuple[str, Any] | None:
    """Array an affine operand can be read from directly, else None to build a buffer."""
    leaf = info.leaves.get(code.strip())
    if leaf is None or not isinstance(leaf.node, nodes.AccessNode):
        return None
    name = leaf.node.data
    # Aliasing the carrier: the scan writes it while reading, so this needs the snapshot.
    if name == info.out_name:
        return None
    desc = sdfg.arrays.get(name)
    if not isinstance(desc, data.Array) or isinstance(desc, (data.View, data.Reference)) or len(desc.shape) != 1:
        return None
    subset = leaf.memlet.subset if leaf.memlet.data == name else leaf.memlet.other_subset
    if subset is None:
        return None
    loop = info.body_state.parent_graph
    assert isinstance(loop, LoopRegion)
    axis, offset, others, coef = classify_subset(subset, loop.loop_variable)
    if axis != 0 or coef != 1 or others or offset is None:
        return None
    return name, offset


def mutate_body_to_affine_buffers(
    info: _AffineScan,
    delta_buf: str | None,
    coef_buf: str | None,
    coef2_buf: str | None = None,
    den_buf: str | None = None,
):
    """Replace the recurrence with per-iteration coefficient/delta writes."""
    state = info.body_state
    loop = state.parent_graph
    assert isinstance(loop, LoopRegion)
    idx = symbolic.simplify(symbolic.pystr_to_symbolic(loop.loop_variable) - info.iter_start)

    if coef_buf is not None:
        emit_affine_build_tasklet(state, info, "affine_coef", info.coef_code, coef_buf, idx)
    if delta_buf is not None:
        emit_affine_build_tasklet(state, info, "affine_delta", info.delta_code, delta_buf, idx)
    if coef2_buf is not None:
        emit_affine_build_tasklet(state, info, "affine_coef2", required(info.coef2_code), coef2_buf, idx)
    if den_buf is not None:
        emit_affine_build_tasklet(state, info, "affine_den", required(info.den_code), den_buf, idx)

    state.remove_edge(info.write_edge)
    for node in info.chain:
        if node in state.nodes():
            state.remove_node(node)
    # The carrier's read and write AccessNodes are what carried the dependence; with the chain
    # gone they are isolated, and leaving them would keep the loop looking carried to LoopToMap.
    # An operand wired directly to its array (:func:`direct_operand`) leaves its leaf isolated for
    # the same reason -- no build tasklet reads it here any more -- and an isolated access node
    # fails validation, so every one the rewrite orphaned goes, not only the carrier's.
    for node in list(state.nodes()):
        if isinstance(node, nodes.AccessNode) and state.degree(node) == 0:
            state.remove_node(node)


def emit_affine_scan(
    state: SDFGState,
    sdfg: SDFG,
    info: _AffineScan,
    delta_buf: str | None,
    coef_buf: str | None,
    trip: Any,
    direct_delta: tuple[str, Any] | None = None,
    direct_coef: tuple[str, Any] | None = None,
    coef2: tuple[str | None, tuple[str, Any] | None] = (None, None),
    den: tuple[str | None, tuple[str, Any] | None] = (None, None),
):
    """Affine Scan over the carry distance with coefficient and delta buffers."""
    out_desc = sdfg.arrays[info.out_name]
    write_start = symbolic.simplify(info.iter_start + info.k_w)
    second_order = info.coef2_code is not None and info.den_code is None
    op = ScanOp.MOEBIUS if info.den_code is not None else ScanOp.LINEAR2 if second_order else ScanOp.AFFINE
    node = Scan(name=f"{state.label}_op", op=op, exclusive=False)
    # Set after construction: ``stride`` is a Property, and Scan's ``__init__`` forwards its
    # keyword arguments to CodeNode, which has no such parameter.
    node.stride = info.stride
    state.add_node(node)

    # ONE seed per residue class: at carry distance S the recurrence is S independent scans, and
    # class ``r`` enters at the carrier element the sequential loop would have read on its first
    # visit to that class -- the S elements ending where the contiguous form's single seed sits.
    #
    # At S == 1 that is one element, and it stays a SCALAR rather than becoming a one-element
    # array: codegen hands a scalar to the tasklet by value and an array by pointer, and the
    # contiguous body spells its seed as a value. A length-1 array here compiles the seed into a
    # pointer the body then uses as a number.
    # The second-order recurrence enters with TWO elements, (out[start + k_w - 2], out[start + k_w - 1]).
    seed_count = 2 if second_order else info.stride
    seed_axis = symbolic.simplify(info.iter_start + info.k_r - (1 if second_order else 0))
    if info.reverse:
        seed_axis = symbolic.simplify(info.k_r - info.iter_start)
    contiguous = symbolic.simplify(info.stride) == 1 and not second_order
    if contiguous:
        seed_name, _ = sdfg.add_scalar(
            f"{_SEED_SCALAR_PREFIX}{info.out_name}", out_desc.dtype, transient=True, find_new_name=True
        )
        seed_last = seed_axis
        seed_hi: symbolic.SymbolicType | int = 0
    else:
        seed_name, _ = sdfg.add_array(
            f"{_SEED_SCALAR_PREFIX}{info.out_name}", (seed_count,), out_desc.dtype, transient=True, find_new_name=True
        )
        seed_last = symbolic.simplify(seed_axis + seed_count - 1)
        seed_hi = symbolic.simplify(seed_count - 1)
    seed_an = state.add_access(seed_name)
    node.add_in_connector(INIT_CONNECTOR_NAME)
    state.add_edge(
        state.add_read(info.out_name),
        None,
        seed_an,
        None,
        mm.Memlet(
            data=info.out_name,
            subset=subsets.Range([(seed_axis, seed_last, 1)]),
            other_subset=subsets.Range([(0, seed_hi, 1)]),
        ),
    )
    state.add_edge(
        seed_an, None, node, INIT_CONNECTOR_NAME, mm.Memlet(data=seed_name, subset=subsets.Range([(0, seed_hi, 1)]))
    )

    def wire(conn: str, buf: str | None, direct: tuple[str, Any] | None) -> None:
        """Connect one operand: the built buffer, or the slice of the array it copied."""
        if direct is None:
            state.add_edge(
                state.add_read(required(buf)),
                None,
                node,
                conn,
                mm.Memlet(data=buf, subset=subsets.Range([(0, trip - 1, 1)])),
            )
            return
        name, offset = direct
        lo = symbolic.simplify(info.iter_start + offset)
        state.add_edge(
            state.add_read(name),
            None,
            node,
            conn,
            mm.Memlet(data=name, subset=subsets.Range([(lo, symbolic.simplify(lo + trip - 1), 1)])),
        )

    wire(INPUT_CONNECTOR_NAME, delta_buf, direct_delta)
    wire(COEF_CONNECTOR_NAME, coef_buf, direct_coef)
    if info.coef2_code is not None:
        wire(COEF2_CONNECTOR_NAME, *coef2)
    if info.den_code is not None:
        wire(DEN_CONNECTOR_NAME, *den)
    if info.reverse:
        emit_reversed_store(state, sdfg, node, info, trip)
        return
    state.add_edge(
        node,
        OUTPUT_CONNECTOR_NAME,
        state.add_write(info.out_name),
        None,
        mm.Memlet(data=info.out_name, subset=subsets.Range([(write_start, write_start + trip - 1, 1)])),
    )


def emit_reversed_store(state: SDFGState, sdfg: SDFG, node: Scan, info: _AffineScan, trip: Any) -> None:
    """A reverse sweep's scan writes in iteration order into a buffer; a map stores element ``k`` to
    ``out[k_w - start - k]``, where iteration ``start + k`` wrote it."""
    out_desc = sdfg.arrays[info.out_name]
    buf = sdfg.add_array(
        f"{_SCAN_BUF_PREFIX}{info.out_name}", [trip], out_desc.dtype, transient=True, find_new_name=True
    )[0]
    buf_node = state.add_access(buf)
    state.add_edge(
        node, OUTPUT_CONNECTOR_NAME, buf_node, None, mm.Memlet(data=buf, subset=subsets.Range([(0, trip - 1, 1)]))
    )
    last = symbolic.simplify(info.k_w - info.iter_start)
    state.add_mapped_tasklet(
        f"{state.label}_reverse",
        {"__k": subsets.Range([(0, trip - 1, 1)])},
        {"__in": mm.Memlet(data=buf, subset="__k")},
        "__out = __in",
        {"__out": mm.Memlet(data=info.out_name, subset=f"{symbolic.symstr(last)} - __k")},
        external_edges=True,
        input_nodes={buf: buf_node},
    )


@properties.make_properties
@transformation.explicit_cf_compatible
class LiftScans(ppl.Pass):
    """Lift loop-carried values to scans: finite/general rounds around a residual round exposing further scans."""

    CATEGORY: str = "Canonicalization"

    interchange_carry_with_map = properties.Property(
        dtype=bool,
        default=True,
        desc=(
            "If True, also detect the Map-wrapped carry shape (outer carry-axis "
            "``LoopRegion`` whose body holds the carry inside a Map) and lift it via "
            "loop interchange as part of the residual composite/scalar-carry scan row."
        ),
    )

    target = properties.Property(
        dtype=str,
        default="cpu",
        choices=["cpu", "gpu"],
        desc=(
            "Target policy for the lift. Matching is target-independent; this decides "
            "only whether a match is worth taking."
        ),
    )

    lift_counter = properties.Property(
        dtype=bool,
        default=True,
        desc="Lift the COUNTER row (a carried counter as an exclusive scan of its increments).",
    )

    lift_finite = properties.Property(
        dtype=bool,
        default=True,
        desc="Lift the FINITE_STATE row (a proven-finite or GF(2)-affine carried state as a StateScan).",
    )

    lift_compaction = properties.Property(
        dtype=bool,
        default=True,
        desc="Lift the COMPACTION row (a guarded append as mask, exclusive scan and guarded scatter).",
    )

    lift_scan = properties.Property(
        dtype=bool,
        default=True,
        desc="Lift the general array-carried AFFINE/LINEAR_RECURRENCE and associative scan rows.",
    )

    lift_nested_scan = properties.Property(
        dtype=bool,
        default=False,
        desc=(
            "Controls the NESTED (vector) scan shape ``for j: for i: a[j,i] = "
            "a[j-1,i] OP b[j,i]`` -- a carry loop ``j`` wrapping a data-parallel "
            "inner loop ``i``. With the default ``False`` the lift is REFUSED when "
            "the inner loop is parallelizable: the carry loop is left as a plain "
            "sequential ``LoopRegion`` and the inner loop is mapped by ``LoopToMap`` "
            "(``for j(seq): map[i]``) -- a contiguous unit-stride map with no ``Scan`` "
            "libnode, the preferred shape after ``MinimizeAccessStrides`` interchanges "
            "the unit-stride axis innermost. Set ``True`` to still lift the vector "
            "scan (a ``Scan`` with a Map over the inner axis). Non-parallelizable "
            "inner loops are lifted regardless (there is no map to keep)."
        ),
    )

    lift_residual = properties.Property(
        dtype=bool,
        default=False,
        desc="Lift composite-body, scalar-carry and map-interchange scan spellings between two general scan rounds.",
    )

    #: The container the last phase-3 probe refused on, a scratch array :meth:`split_scratch` may give the loop.
    held_on: str | None = None

    def __init__(
        self,
        interchange_carry_with_map: bool = True,
        target: str = "cpu",
        lift_counter: bool = True,
        lift_compaction: bool = True,
        lift_finite: bool = True,
        lift_scan: bool = True,
        lift_residual: bool = False,
        lift_nested_scan: bool = False,
        only: list[LoopRegion] | None = None,
    ) -> None:
        super().__init__()
        self.interchange_carry_with_map = interchange_carry_with_map
        self.target = target
        self.lift_counter = lift_counter
        self.lift_compaction = lift_compaction
        self.lift_finite = lift_finite
        self.lift_scan = lift_scan
        self.lift_residual = lift_residual
        self.lift_nested_scan = lift_nested_scan
        # When given, only these loops are candidates (the segments a split left behind).
        self._only = only

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    @staticmethod
    def inner_loop_parallelizable(inner_loop: LoopRegion, sdfg: SDFG) -> bool:
        """``True`` iff the nested scan's inner loop is a DOALL loop ``LoopToMap``
        would parallelize -- i.e. there is a map to keep instead of lifting."""
        try:
            return loop_parallelizes(inner_loop)
        except Exception:  # noqa: BLE001 -- oracle refuses exotic shapes -> not a keepable map
            return False

    def specialize_scan_under_stride_guard(
        self, parent: ControlFlowRegion, loop: LoopRegion, guard: str, sdfg: SDFG, infos: list["_Scan"]
    ):
        """Split a symbolic-stride scan into scan when stride >= 1 else the sequential loop; span <= stride discharges to a bare Map."""

        def _lift(par_loop: LoopRegion, par_region: ControlFlowRegion, owner: SDFG):
            par_infos = _match_all(par_loop, owner)
            par_infos = [info for info in par_infos if _masked_scan_has_known_identity(info, owner)]
            if par_infos and not self.lift_nested_scan:
                par_infos = [
                    info
                    for info in par_infos
                    if not (info.inner_loop is not None and self.inner_loop_parallelizable(info.inner_loop, owner))
                ]
            for info in par_infos:
                rewrite_scan_loop(par_region, par_loop, info, owner, self.target == "cpu")

        if stride_guard_is_statically_dischargeable(infos, sdfg.facts()):
            # The proof replaces ``LoopToMap``'s dependence test, which cannot see that the apparent recurrence needs
            # two in-range iterations ``scan_stride`` apart. A loop over ``SMALL`` symbols stays a loop and runs in
            # order, so it needs neither the guard nor the specialization. Same contract as
            # ``WavefrontSkew._convert_inner_to_map``.
            parallelize_loop(sdfg, loop, proven=True)
            return
        # The fallback knows the guard failed (``stride <= 0``), which ends matching it again (``_stride_disproven``);
        # unpinned, it stays open to the passes for that case (BreakAntiDependence's read-ahead rename)
        specialize_loop_under_condition(loop, guard, _lift, sdfg, pin=False)

    def specialize_affine_by_distance(
        self, parent: ControlFlowRegion, loop: LoopRegion, info: "_AffineScan", sdfg: SDFG
    ) -> None:
        """Split a symbolic-distance affine recurrence into scan (K>=1), map (K==0), and sequential (K<0) clones."""
        distance = symbolic.symstr(info.stride)

        def lift_scan(par_loop: LoopRegion, par_region: ControlFlowRegion, owner: SDFG) -> None:
            again = match_affine_scan(par_loop, owner)
            if again is not None:
                rewrite_affine_scan(par_region, par_loop, again, owner)

        def split_zero_from_negative(seq_loop: LoopRegion, seq_region: ControlFlowRegion, owner: SDFG) -> None:
            specialize_loop_under_condition(seq_loop, f"({distance}) == 0", pin_zero_distance, owner)

        def pin_zero_distance(zero_loop: LoopRegion, zero_region: ControlFlowRegion, owner: SDFG) -> None:
            # Inside this clone only: the carry distance IS zero, so say so. ``a[i - K]`` becomes
            # ``a[i]`` and the body is a plain elementwise update LoopToMap takes afterwards.
            #
            # Substituting a VALUE, not renaming a symbol, so the replacement is handed over as
            # ``symrepl`` with ``replace_keys=False``: the carry distance need not be a bare name
            # (a symbolic one reaches here as ``-py_floor(LEN_1D, 2)``), and a name is the only
            # thing the string-keyed form can mint a symbol from.
            zero_repl: dict[symbolic.SymbolicType, symbolic.SymbolicType] = {info.stride: as_expr("0")}
            zero_loop.replace_dict({}, symrepl=zero_repl, replace_keys=False)

        # The negative arm is what is left after the two guards, and it is left as the sequential
        # loop it was: BreakAntiDependence is a separate pass, and the canonicalize pipeline runs
        # it over the whole SDFG afterwards, where this clone is just another loop to it.
        conditional = specialize_loop_under_condition(loop, f"({distance}) >= 1", lift_scan, sdfg)
        if conditional is None:
            return
        # The ELSE branch, reached through the block the split returned rather than by label: all
        # three clones carry the original loop's label, so a search would find the scan arm.
        for condition, region in conditional.branches:
            if condition is not None:
                continue
            for block in region.nodes():
                if isinstance(block, LoopRegion):
                    split_zero_from_negative(block, region, sdfg)
                    return

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: how many loops the enabled scan rows lifted, or ``None``."""
        if self._only is not None and not self._only:
            return None
        # The FINITE_STATE row runs at the recognizer sites only (the ingest site passes lift_finite=False: the raw
        # frontend loop has not yet been normalized and its proof there lifts early, before ``before_lifting``).
        lifted = self.lift_finite_scans(sdfg, pipeline_results)
        planned = self.scan_plan(sdfg, pipeline_results)
        rows = {row for _, _, row in planned}
        # The COUNTER row: an exclusive scan of the increments. The plan only sees dataflow carries, while pipeline
        # counters are interstate symbols the frontend bumps on an edge (ticket 13-C): an empty plan, or a loop the
        # plan cannot see, still runs the take-over lift. The gate below is a pure no-op skip for the counter driver
        # only: no loop matches the lift and none reaches its segment probe, so running it would change nothing. The
        # COMPACTION row below is not gated on the plan: the carried analysis misses the pipeline shape (the prefix
        # folds the scatter's tasklet into a direct copy, which ``carried_values`` needs a tasklet to see), so gating
        # it on the plan misses every real compaction until the analysis covers copies.
        if self.lift_counter and (
            ScanRow.COUNTER in rows or not planned or self.counter_shapes(sdfg, pipeline_results)
        ):
            # A lifted loop's body moves into a map's nested SDFG: its inner counters (QE's ``ijh`` per species) lift next round
            for round_number in range(MAX_ROUNDS):
                lifted_now = 0
                for entry in index_loops(sdfg):
                    sd, loop = entry.owner, entry.loop
                    if not attached(loop, sd):
                        continue
                    self.held_on = None
                    match = self.match(sd, loop) or self.match_several_bumps(sd, loop)
                    # A scratch array the iterations share (QE init_us_2's ``sk``) is privatized only later in the
                    # pipeline, after the counter stopped being a symbol: give the loop its own copy now, and ask again
                    while match is None and self.held_on is not None and self.split_scratch(sd, loop, self.held_on):
                        self.held_on = None
                        match = self.match(sd, loop) or self.match_several_bumps(sd, loop)
                    if match is not None:
                        self.lift(sd, match)
                        lifted_now += 1
                lifted += lifted_now
                if not lifted_now:
                    break
            if lifted:
                sdfg.reset_cfg_list()
        # The COMPACTION row: mask, exclusive scan, guarded scatter, native here.
        if self.lift_compaction:
            # ONE resolver for the whole run; each lift invalidates the SDFG it rewrote.
            resolver = scopes.ScopedSymbolResolver()
            for entry in candidate_loops(sdfg, pipeline_results):
                sd, region = entry.owner, entry.loop
                if not region.loop_variable:
                    continue
                if not self.is_attached(region, sd):
                    continue
                m = self.match_loop(region, sd)
                if m is None:
                    continue
                self.rewrite(m, resolver, self.count_width(m))
                lifted += 1
        if self.lift_scan:
            lifted += self.lift_general_scans(sdfg)
        if self.lift_residual:
            # Avoid an import cycle: residual matchers reuse general-scan helpers from this module.
            from dace.transformation.passes.canonicalize.idiom_recognition.loop_to_scan import (
                lift_composite_and_scalar_carries,
            )

            lifted += lift_composite_and_scalar_carries(
                sdfg, pipeline_results, self.interchange_carry_with_map, self._only
            )
        if self.lift_scan and self.lift_residual:
            lifted += self.lift_finite_scans(sdfg, pipeline_results)
            lifted += self.lift_general_scans(sdfg)
        return lifted or None

    def lift_finite_scans(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int:
        """Lift every candidate loop whose carried state is a proven-finite or GF(2)-affine scan into a StateScan; returns how many."""
        if not self.lift_finite:
            return 0
        lifted = 0
        # Dataflow carry analysis misses interstate-symbol states; scan_node proves those steps directly.
        loops = [entry.loop for entry in candidate_loops(sdfg, pipeline_results)]
        if self._only is not None:
            only = {id(loop) for loop in self._only}
            loops = [loop for loop in loops if id(loop) in only]
        for loop in loops:
            made = scan_node(loop)
            if made is None:
                continue
            lift_state_scan(loop, made[0], made[1], self.target)
            lifted += 1
        return lifted

    def lift_general_scans(self, sdfg: SDFG) -> int:
        """Lift every matched array-carried, affine and multi-slot scan candidate into Scan nodes; returns how many."""
        lifted = 0
        # The general SCAN row: array-carried and affine shapes, matcher-decided. The carried plan
        # misses computed deltas and conditional bodies that ``_match_all`` handles, so it cannot gate this walk.
        if self.lift_scan:
            # ``owner`` -- NOT ``sdfg`` -- is what every matcher and rewrite below gets: a loop
            # inside a NestedSDFG names ITS OWN SDFG's arrays. See :func:`candidate_loops`.
            for loop, parent, owner in selected_loop_candidates(index_loops(sdfg), self._only):
                if loop.pinned_by:
                    # A deliberate sequential fallback spliced in by a prior stride
                    # specialization (below); re-matching it would recurse into
                    # another if/else. Leave it as the original sequential loop.
                    continue
                infos = _match_all(loop, owner, allow_multi_slot=True)
                if not infos and fission_blocked_scan_tasklets(loop, owner):
                    infos = _match_all(loop, owner, allow_multi_slot=True)
                infos = [info for info in infos if _masked_scan_has_known_identity(info, owner)]
                if self.target == "gpu" and residue_classes_too_narrow_for_gpu(infos):
                    # Matched, and deliberately not taken: leave the loop for LoopToMap / the
                    # sequential fallback, which this device measures far faster.
                    continue
                # Multi-slot shape (several independent scans on distinct constant
                # slots of one carrier -- ``acc[0,i]``, ``acc[1,i]``, ...): the shared
                # body can't go through the per-info ``rewrite_scan_loop`` path (ambiguous
                # write lookup). Route it to the dedicated multi-slot rewrite, or
                # leave it sequential if it isn't a clean forward-flat slot set.
                if infos and _is_multi_slot(infos):
                    if _multi_slot_liftable(infos):
                        _lift_nonempty(
                            parent, loop, owner, lambda region: _rewrite_multi_slot(region, loop, infos, owner)
                        )
                        lifted += 1
                        continue
                    # Not a clean forward-flat slot set (e.g. the nested cloudsc
                    # ``zvqx[r, jk, jl]`` shape): drop the match and fall through, exactly as the old
                    # multi-slot refuse did.
                    infos = []
                # NESTED (vector) scan default: when the matched scan wraps a
                # data-parallel inner loop, prefer to KEEP THE MAP INSIDE -- leave
                # this carry loop sequential and let ``LoopToMap`` map the inner
                # loop (``for j(seq): map[i]``). That avoids a ``Scan`` over a
                # strided apply and is the shape ``MinimizeAccessStrides`` sets up
                # by moving the unit-stride parallel axis innermost. Lifting the
                # vector scan is opt-in via ``lift_nested_scan``. A non-parallel
                # inner loop has no map to keep, so it is lifted regardless.
                if infos and not self.lift_nested_scan:
                    infos = [
                        info
                        for info in infos
                        if not (info.inner_loop is not None and self.inner_loop_parallelizable(info.inner_loop, owner))
                    ]
                if infos:
                    guard = _symbolic_stride_guard(infos, owner.facts())
                    if guard is not None and _stride_disproven(infos, SymbolResolver().facts_at(loop)):
                        continue
                    if guard is not None:
                        # At least one matched scan has a symbolic stride whose sign
                        # is unproven. The residue-class decomposition is valid only
                        # for stride >= 1, so specialize the loop into
                        # ``if stride >= 1: <scan pipeline> else: <sequential loop>``
                        # rather than lift unconditionally: a violating runtime value
                        # (stride 0 -> a degenerate in-place update) degrades to the
                        # sequential fallback and still computes correctly.
                        _lift_nonempty(
                            parent,
                            loop,
                            owner,
                            lambda region: self.specialize_scan_under_stride_guard(region, loop, guard, owner, infos),
                        )
                        lifted += 1
                        continue

                    def rewrite_all(region: ControlFlowRegion) -> None:
                        for info in infos:
                            rewrite_scan_loop(region, loop, info, owner, self.target == "cpu")

                    _lift_nonempty(parent, loop, owner, rewrite_all)
                    lifted += len(infos)
                    continue
                # The AFFINE shape, the first-order LINEAR recurrence the matcher above
                # refuses on purpose. Tried only after it declines, so a loop the scalar ops
                # can lift keeps its existing lowering unchanged.
                aff = match_affine_scan(loop, owner)
                # Several carried arrays: the affine match needs exactly one, so at most one of the two applies
                lifted += lift_split_carriers(parent, loop, owner)
                if aff is not None:
                    if carry_distance_kind(aff.stride, SymbolResolver().facts_at(loop)) == "guard":
                        rewrite = lambda region: self.specialize_affine_by_distance(region, loop, aff, owner)
                    else:
                        rewrite = lambda region: rewrite_affine_scan(region, loop, aff, owner)
                    _lift_nonempty(parent, loop, owner, rewrite)
                    lifted += 1
            if lifted > 0:
                # Narrow the freshly-emitted state-level memlets on the new
                # ``Scan`` + seed-add states. The rewrite uses array-extent memlets
                # for the buffer wires; running whole-SDFG propagation collapses
                # them to the actual ``[scan_axis, *non_scan]`` ranges so
                # downstream consumers (RedundantArrayCopying, codegen) see the
                # tight subset rather than the conservative one.

                propagate_memlets_sdfg(sdfg)
        return lifted

    def counter_shapes(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> bool:
        """Counter loop shapes in this region."""
        for entry in candidate_loops(sdfg, pipeline_results):
            sd, loop = entry.owner, entry.loop
            if not attached(loop, sd):
                continue
            self.held_on = None
            if self.match(sd, loop) or self.match_several_bumps(sd, loop) or self.held_on is not None:
                self.held_on = None
                return True
        self.held_on = None
        return False

    def scan_plan(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> list[tuple[LoopRegion, Carried, ScanRow]]:
        """Every ``(loop, carried value, row)`` with a scan row, outer loops first. Reads only."""
        return plan_rows(sdfg, pipeline_results, lambda value, siblings: classify_scan(value))

    def counter_loop_recurrences(
        self, loop: LoopRegion
    ) -> (
        tuple[
            list[tuple[AbstractControlFlowRegion, InterstateEdge]],
            list[InterstateEdge],
            list[tuple[AbstractControlFlowRegion, InterstateEdge, str, str]],
        ]
        | None
    ):
        """``(located, edges, recurrent)`` for a unit-stride countable loop with no early exits, else ``None``."""
        if not loop.loop_variable or loop.inverted or get_loop_stride(loop) != 1:
            return None
        if get_init_assignment(loop) is None or get_loop_end(loop) is None:
            return None
        if any(isinstance(b, (BreakBlock, ContinueBlock, ReturnBlock)) for b in loop.all_control_flow_blocks()):
            return None
        located = [(region, edge) for region in loop.all_control_flow_regions() for edge in region.edges()]
        edges = [edge for _, edge in located]
        recurrent = [
            (region, edge, name, rhs)
            for region, edge in located
            for name, rhs in edge.data.assignments.items()
            if name in names_in(rhs)
        ]
        return located, edges, recurrent

    def match(self, sdfg: SDFG, loop: LoopRegion) -> CounterMatch | None:
        """The match for ``loop``, or ``None`` when it is not the pattern or the lift is not sound."""
        found = self.counter_loop_recurrences(loop)
        if found is None:
            return None
        located, edges, recurrent = found
        temp = None
        if not recurrent:
            recurrent = self.copied_recurrence(located)
            temp = recurrent[0][4] if len(recurrent) == 1 else None
        if len(recurrent) != 1:
            return None  # no carried symbol, or several: no single scan
        region, bump, counter, rhs = recurrent[0][:4]
        step = step_of(counter, rhs)
        if step is None or counter == loop.loop_variable or not bump.data.is_unconditional():
            return None
        if counter not in sdfg.symbols or sdfg.symbols[counter] not in dtypes.INTEGER_TYPES:
            return None
        if sum(1 for edge in edges for name in edge.data.assignments if name == counter) != 1:
            return None
        # A bump inside an inner loop runs any number of times: its iteration adds up all of them (QE's ``ijh``)
        nested = False
        enclosing = region
        while enclosing is not loop:
            nested = nested or isinstance(enclosing, LoopRegion)
            enclosing = enclosing.parent_graph
        derived = self.derived_symbols(edges, counter, [bump]) - {temp}
        if temp is not None and (
            any(temp in state.free_symbols for state in loop.states())
            or sum(temp in names_in(v) for edge in edges for v in edge.data.assignments.values()) != 1
        ):
            return None  # the bumped value is read before the bump
        moving = derived | {counter}
        if names_in(step) & moving or self.conditions_read(loop) & moving:
            return None  # the increments are not computable without the counter
        kept = self.control_slice(sdfg, loop, moving)
        if kept is None:
            return None  # a test, bound or step reads data phase 1 cannot recompute without the counter
        states = list(loop.states())
        if not any(s.free_symbols & moving for s in states):
            return None  # the counter is only read after the loop: a reduction, not a scan
        cursor_arrays = self.cursor_arrays(states, counter, derived)
        if cursor_arrays is None:
            return None  # a nested SDFG sees the counter, or a derived symbol indexes an array
        every_iteration = region is loop and linear_chain(loop) is not None
        assigned = {name for edge in edges for name in edge.data.assignments} | {loop.loop_variable}
        if every_iteration and "[" not in step and not names_in(step) & assigned:
            return None  # ``c = c + K`` every iteration: the induction-variable substitution closes it
        if not cursor_arrays:
            return CounterMatch(
                loop, counter, step, bump.data, frozenset(derived), every_iteration, temp=temp, nested=nested, kept=kept
            )
        if derived or "[" in step:
            return None
        if symbolic.pystr_to_symbolic(step).is_number and (not nested or self.closable(loop, region, assigned)):
            return None  # a constant step: the induction-variable substitution or the compaction lift owns it
        segment_step = self.symbol_holding(sdfg, loop, step) or step
        if not self.segments_are_own(sdfg, loop, region, bump, counter, segment_step, cursor_arrays):
            return None
        if not self.parallel_with_contract(loop, counter, cursor_arrays):
            return None  # phase 3 would stay in order: three passes for nothing
        nonnegative = symbolic.provably_nonnegative(symbolic.pystr_to_symbolic(step), sdfg.facts())
        if nested and not nonnegative:
            return None  # the check of the iterations' sums would not see one negative bump among them
        return CounterMatch(
            loop,
            counter,
            step,
            bump.data,
            frozenset(derived),
            every_iteration,
            cursor_arrays,
            nonnegative,
            temp,
            nested,
            kept,
        )

    def match_several_bumps(self, sdfg: SDFG, loop: LoopRegion) -> CounterMatch | None:
        """Several bump sites whose per-iteration sum is the increment."""
        found = self.counter_loop_recurrences(loop)
        if found is None:
            return None
        _, edges, recurrent = found
        counter = recurrent[0][2] if len(recurrent) > 1 else None
        if counter is None or any(entry[2] != counter for entry in recurrent) or counter == loop.loop_variable:
            return None
        if counter not in sdfg.symbols or sdfg.symbols[counter] not in dtypes.INTEGER_TYPES:
            return None
        bumps = self.nonnegative_bumps(sdfg, counter, recurrent)
        if bumps is None or sum(1 for edge in edges for name in edge.data.assignments if name == counter) != len(bumps):
            return None
        if self.derived_symbols(edges, counter, [edge for region, edge, step in bumps]):
            return None
        assigned = {name for edge in edges for name in edge.data.assignments} | {loop.loop_variable}
        if all(
            symbolic.pystr_to_symbolic(step).is_number and self.closable(loop, region, assigned)
            for region, edge, step in bumps
        ):
            return None  # constant bumps no guard skips: the induction-variable substitution closes them
        if counter in self.conditions_read(loop):
            return None
        kept = self.control_slice(sdfg, loop, {counter})
        states = list(loop.states())
        if kept is None or not any(counter in {str(f) for f in s.free_symbols} for s in states):
            return None
        cursor_arrays = self.cursor_arrays(states, counter, OrderedSet())
        if cursor_arrays is None:
            return None
        if cursor_arrays and not (
            self.several_segments_are_own(sdfg, loop, bumps, counter, cursor_arrays)
            and self.parallel_with_contract(loop, counter, cursor_arrays)
        ):
            return None
        first = bumps[0]
        return CounterMatch(
            loop, counter, str(first[2]), first[1].data, frozenset(), False, cursor_arrays, kept=kept, multi=True
        )

    def nonnegative_bumps(self, sdfg: SDFG, counter: str, recurrent: list) -> list | None:
        """Whether every bump increment is provably nonnegative."""
        bumps = [(region, edge, step_of(counter, rhs)) for region, edge, name, rhs in recurrent]
        facts = sdfg.facts()
        # Every bump must add a proven nonnegative step that is free of the counter and runs unconditionally
        for region, edge, step in bumps:
            if step is None or "[" in step or counter in names_in(step) or not edge.data.is_unconditional():
                return None
            if not symbolic.provably_nonnegative(symbolic.pystr_to_symbolic(step), facts):
                return None
        return bumps

    def preceding_steps(self, state: SDFGState, loop: LoopRegion, bumps: list) -> Any | None:
        """The sum of the steps of the bumps every path to ``state`` runs in its iteration; ``None`` under an inner
        loop or a region that is not one chain."""
        total = sympy.Integer(0)
        block: Any = state
        # Climb from the access to the loop, summing the bumps that surely ran before it in each enclosing chain
        while block is not loop:
            region = block.parent_graph
            if isinstance(region, ConditionalBlock):
                block = region
                continue
            if region is None or (isinstance(region, LoopRegion) and region is not loop):
                return None
            chain = linear_chain(region)
            if chain is None:
                return None
            # A bump earlier in the same chain surely ran before the access
            for bump_region, edge, step in bumps:
                if bump_region is region and chain.index(edge.dst) <= chain.index(block):
                    total = total + symbolic.pystr_to_symbolic(step)
            block = region
        return total

    def access_subsets_in_segment(self, state: SDFGState, accesses: list[nodes.AccessNode], check: Any) -> bool:
        """True if every top-level access in ``accesses`` has a dimension satisfying ``check(begin, end)`` on every
        non-empty incident subset."""
        for node in accesses:
            if state.entry_node(node) is not None:
                return False
            sides = [e.data.get_dst_subset(e, state) for e in state.in_edges(node) if not e.data.is_empty()]
            sides += [e.data.get_src_subset(e, state) for e in state.out_edges(node) if not e.data.is_empty()]
            for subset in sides:
                if not isinstance(subset, subsets.Range) or not any(
                    check(begin, end) for begin, end, _ in subset.ranges
                ):
                    return False
        return True

    def several_segments_are_own(
        self, sdfg: SDFG, loop: LoopRegion, bumps: list, counter: str, arrays: frozenset[str]
    ) -> bool:
        """Whether segments own disjoint writes."""
        facts = sdfg.facts()
        for state in loop.states():
            accesses = [n for n in state.data_nodes() if n.data in arrays]
            if not accesses:
                continue
            ran = self.preceding_steps(state, loop, bumps)
            if ran is None or not self.access_subsets_in_segment(
                state, accesses, lambda b, e, r=ran: self.index_after_bumps(b, e, counter, r, facts)
            ):
                return False
        return True

    def index_after_bumps(self, begin: Any, end: Any, counter: str, ran: Any, facts: Any) -> bool:
        """Whether ``[begin, end]``, through the counter ``c``, stays in ``[c - ran + 1, c]``."""
        c = symbolic.pystr_to_symbolic(counter)
        begin, end, c, ran = symbolic.equalize_symbols_across(begin, end, c, ran)
        if c not in begin.free_symbols | end.free_symbols:
            return False
        first, last = sympy.expand(begin - c), sympy.expand(end - c)
        if c in first.free_symbols or c in last.free_symbols:
            return False
        return symbolic.provably_le(1 - ran, first, facts) and symbolic.provably_le(last, 0, facts)

    def closable(self, loop: LoopRegion, region: ControlFlowRegion, assigned: set[str]) -> bool:
        """Whether a counter segment can close over its range."""
        between = []
        enclosing = region
        while enclosing is not loop:
            if isinstance(enclosing, ConditionalBlock):
                return False
            if isinstance(enclosing, LoopRegion):
                between.append(enclosing)
            enclosing = enclosing.parent_graph
        moving = set(assigned) | {inner.loop_variable for inner in between}
        for inner in between:
            bounds = (get_init_assignment(inner), get_loop_end(inner))
            if any(b is None or {str(f) for f in sympy.sympify(b).free_symbols} & moving for b in bounds):
                return False
        return True

    def copied_recurrence(self, located: list) -> list[tuple]:
        """``(region, bump, c, t_rhs, t)`` for each ``c = t`` whose ``t``, assigned once and in the same region, is
        ``t = c + s``: the frontend's spelling of ``c = c + s`` through a call such as ``max``."""
        sites: dict[str, list] = {}
        for region, edge in located:
            for name, rhs in edge.data.assignments.items():
                sites.setdefault(name, []).append((region, edge, rhs))
        found = []
        for name, assigned in sites.items():
            if len(assigned) != 1:
                continue
            region, edge, rhs = assigned[0]
            tree = ast.parse(rhs, mode="eval").body
            if not isinstance(tree, ast.Name) or len(sites.get(tree.id, ())) != 1:
                continue
            source_region, source, source_rhs = sites[tree.id][0]
            if source_region is not region or source is edge or name not in names_in(source_rhs):
                continue
            # ``t`` is computed on the path before ``c`` takes it, in the same iteration
            chain = linear_chain(region)
            if (
                chain is not None
                and source.data.is_unconditional()
                and chain.index(source.dst) <= chain.index(edge.src)
            ):
                found.append((region, edge, name, source_rhs, tree.id))
        return found

    def derived_symbols(self, edges: list, counter: str, bumps: list[Any]) -> set[str]:
        """The symbols the loop assigns from the counter, directly or through another such symbol."""
        derived: set[str] = set()
        changed = True
        while changed:
            changed = False
            for edge in edges:
                for name, rhs in edge.data.assignments.items():
                    if name == counter and any(edge is bump for bump in bumps):
                        continue
                    if name not in derived and names_in(rhs) & (derived | {counter}):
                        derived.add(name)
                        changed = True
        return derived

    def conditions_read(self, loop: LoopRegion) -> set[str]:
        """Every name a branch condition, an interstate condition or a nested loop's header in ``loop`` reads."""
        read: set[str] = set()
        for region in loop.all_control_flow_regions():
            for edge in region.edges():
                read |= names_in(edge.data.condition.as_string)
            if isinstance(region, ConditionalBlock):
                for condition, branch in region.branches:
                    if condition is not None:
                        read |= names_in(condition.as_string)
            if isinstance(region, LoopRegion) and region is not loop:
                for code in (region.init_statement, region.loop_condition, region.update_statement):
                    if code is not None:
                        read |= {n.id for n in ast.walk(ast.parse(code.as_string)) if isinstance(n, ast.Name)}
        return read

    def control_slice(self, sdfg: SDFG, loop: LoopRegion, moving: set[str]) -> frozenset[str] | None:
        """Control slice of a body segment."""
        written = written_data(list(loop.nodes()))
        read = self.conditions_read(loop)
        for region in loop.all_control_flow_regions():
            for edge in region.edges():
                for rhs in edge.data.assignments.values():
                    read |= names_in(rhs)
        needed = read & written
        while True:
            reached: set[str] = set()
            for state in loop.states():
                keep = writers(state, needed)
                for node in keep:
                    if isinstance(node, nodes.AccessNode):
                        reached.add(node.data)
                    elif not isinstance(node, nodes.Tasklet) or any(e.dst not in keep for e in state.out_edges(node)):
                        return None
                    if {str(f) for f in node.free_symbols} & moving:
                        return None
                    for edge in state.in_edges(node):
                        if {str(f) for f in edge.data.free_symbols} & moving:
                            return None
            grown = needed | (reached & written)
            if grown == needed:
                break
            needed = grown
        if any(not sdfg.arrays[name].transient for name in needed):
            return None
        return frozenset(needed)

    def cursor_arrays(self, states: list[SDFGState], counter: str, derived: set[str]) -> frozenset[str] | None:
        """The arrays an access in ``states`` indexes through the counter; ``None`` when a nested SDFG's symbol mapping
        reads the counter or a symbol derived from it, or an index reads a derived symbol (not modeled)."""
        moving = derived | {counter}
        arrays: set[str] = set()
        for state in states:
            for node in state.nodes():
                if isinstance(node, nodes.NestedSDFG) and any(
                    {str(f) for f in symbolic.pystr_to_symbolic(str(v)).free_symbols} & moving
                    for v in node.symbol_mapping.values()
                ):
                    return None
            # Each container at its own side of the memlet: a copy ``A[i] -> B[c]`` indexes ``B`` through ``c``
            for node in state.data_nodes():
                sides = [e.data.get_dst_subset(e, state) for e in state.in_edges(node) if not e.data.is_empty()]
                sides += [e.data.get_src_subset(e, state) for e in state.out_edges(node) if not e.data.is_empty()]
                for subset in sides:
                    names = {str(f) for f in subset.free_symbols} if subset is not None else set()
                    if names & derived:
                        return None
                    if names & moving:
                        arrays.add(node.data)
        # A read-only array the counter indexes (a gather) needs no segment
        return frozenset(arrays) & written_data(states)

    def symbol_holding(self, sdfg: SDFG, loop: LoopRegion, step: str) -> str | None:
        """Another symbol assigned the element ``step`` holds, both read unchanged: QE init_us_2 bumps ``jkb`` by a copy
        of ``nh(nt)`` (a symbol, later a scalar) while its inner loop runs to the symbol ``nh_index := nh[nt]``."""
        term = ast.parse(step, mode="eval").body
        if not isinstance(term, ast.Name):
            return None
        step = term.id
        assigned = [
            (name, rhs.replace(" ", ""))
            for edge in loop.all_interstate_edges()
            for name, rhs in edge.data.assignments.items()
        ]
        if step in sdfg.arrays:
            if sdfg.arrays[step].total_size != 1:
                return None
            sources = [
                f"{edge.src.data}[{edge.data.src_subset or edge.data.subset}]".replace(" ", "")
                for state in loop.states()
                for node in state.data_nodes()
                if node.data == step
                for edge in state.in_edges(node)
                if isinstance(edge.src, nodes.AccessNode)
            ]
        else:
            sources = [rhs for name, rhs in assigned if name == step]
        if len(sources) != 1 or "[" not in sources[0]:
            return None
        element = ast.parse(sources[0], mode="eval").body
        if not isinstance(element, ast.Subscript) or not isinstance(element.value, ast.Name):
            return None
        written = {n.data for state in loop.states() for n in state.data_nodes() if state.in_degree(n) > 0}
        if element.value.id in written or names_in(ast.unparse(element.slice)) & {name for name, rhs in assigned}:
            return None  # the element may change between the two reads
        holders = [name for name, rhs in assigned if rhs == sources[0] and name != step]
        if len(holders) != 1 or sum(name == holders[0] for name, rhs in assigned) != 1:
            return None
        return holders[0]

    def segments_are_own(
        self,
        sdfg: SDFG,
        loop: LoopRegion,
        region: ControlFlowRegion,
        bump: Any,
        counter: str,
        step: str,
        arrays: frozenset[str],
    ) -> bool:
        """Whether body segments own disjoint writes."""
        chain = linear_chain(region)
        if chain is None:
            return False
        bumped_from = chain.index(bump.dst)
        c = symbolic.pystr_to_symbolic(counter)
        s = symbolic.pystr_to_symbolic(step)
        c, s = symbolic.equalize_symbols_across(c, s)
        facts = sdfg.facts()
        for state in loop.states():
            accesses = [n for n in state.data_nodes() if n.data in arrays]
            if not accesses:
                continue
            top, inner = state, []
            while top.parent_graph is not region:
                top = top.parent_graph
                if top is None or top is loop:
                    return False  # outside the region of the bump: an iteration that skips it would touch too
                if isinstance(top, LoopRegion):
                    inner.append(top)
            offset = s if chain.index(top) >= bumped_from else sympy.Integer(0)
            if not self.access_subsets_in_segment(
                state,
                accesses,
                lambda b, e, off=offset, inn=inner: self.dimension_in_segment(b, e, c, s, off, inn, facts),
            ):
                return False
        return True

    def dimension_in_segment(
        self, begin: Any, end: Any, c: Any, s: Any, offset: Any, inner: list[LoopRegion], facts: Any
    ) -> bool:
        """Whether ``[begin, end]``, an index through the counter ``c`` (``c_in + offset`` where it runs), stays in
        ``[c_in, c_in + s)`` over every value of the loops ``inner`` (innermost first)."""
        begin, end, c, s, offset = symbolic.equalize_symbols_across(begin, end, c, s, offset)
        if c not in begin.free_symbols | end.free_symbols:
            return False
        for nested in inner:
            stride = get_loop_stride(nested)
            low, high = get_init_assignment(nested), get_loop_end(nested)
            if stride is None or low is None or high is None or not (stride.is_number and stride > 0):
                return False
            variable, begin, end, low, high = symbolic.equalize_symbols_across(
                symbolic.pystr_to_symbolic(nested.loop_variable), begin, end, low, high
            )
            # An affine bound takes its extreme at one end of the loop's range; an empty range touches nothing
            slopes = (sympy.expand(begin).diff(variable), sympy.expand(end).diff(variable))
            if not all(slope.is_number for slope in slopes):
                return False
            begin = begin.subs(variable, low if slopes[0] >= 0 else high)
            end = end.subs(variable, high if slopes[1] >= 0 else low)
        first = sympy.expand(begin.subs(c, c + offset) - c)
        last = sympy.expand(end.subs(c, c + offset) - c)
        if c in first.free_symbols or c in last.free_symbols:
            return False
        return symbolic.provably_le(0, first, facts) and symbolic.provably_le(last, s - 1, facts)

    def parallel_with_contract(self, loop: LoopRegion, counter: str, arrays: frozenset[str]) -> bool:
        """Whether phase 3 lifts once the segment proof vouches for ``arrays`` and the counter is bound per iteration,
        expanding scratch buffers as :meth:`parallelize` does. On a refusal, :attr:`held_on` names its container."""
        probe = LoopLift()
        probe.contract_arrays, probe.contract_reads = arrays, arrays
        closed = {counter: symbolic.pystr_to_symbolic(loop.loop_variable)}
        if loop_parallelizes(loop, probe, closed_forms=closed):
            return True
        probe.loop, probe.closed_forms = loop, closed
        if rescuing_buffers(probe, loop, []) is not None:
            return True
        self.held_on = probe.last_refusal.container if probe.last_refusal is not None else None
        return False

    @staticmethod
    def split_scratch(sdfg: SDFG, loop: LoopRegion, name: str) -> bool:
        """Scratch array split for one segment."""
        desc = sdfg.arrays.get(name)
        if not isinstance(desc, data.Array) or isinstance(desc, data.View) or not desc.transient:
            return False
        index = AccessIndex(sdfg)
        loop_states = set(loop.states())
        if index.edge_sources(name) or not any(state in loop_states for state in index.states(name)):
            return False
        if not all(
            state in loop_states or ScalarFission.overwritten_unread(state, name, index) for state in index.states(name)
        ):
            return False
        if not BufferExpansion.defined_before_read(loop, name, index, loop_states):
            return False
        copy_name = sdfg.add_datadesc(name, desc.clone(), find_new_name=True)
        renamed: set[SDFGState] = set()
        # Over the loop's states: each access of ``name`` names the copy
        for state in [s for s in index.states(name) if s in loop_states]:
            for node in index.nodes(state, name):
                rename_access(state, node, {name}, copy_name)
            renamed.add(state)
        rename_into_nested_sdfgs(renamed, name, copy_name)
        return True

    def parallelize(self, loop: LoopRegion, arrays: frozenset[str]) -> None:
        """Lift phase 3 now, on the segment proof: the dependence test cannot see it, so no later sweep would."""
        parallelize_loop(loop.sdfg, loop, contract_arrays=arrays, contract_reads=arrays, expand_buffers=True)

    def lift(self, sdfg: SDFG, match: CounterMatch) -> None:
        """Rewrite ``match.loop`` into the increments loop, the scan and the loop with the counter bound per iteration."""
        loop, counter = match.loop, match.counter
        parent = loop.parent_graph
        dtype = sdfg.symbols[counter]
        begin = get_init_assignment(loop)
        trip = symbolic.simplify(get_loop_end(loop) - begin + 1)
        facts = SymbolResolver().facts_at(parent)
        shape = [trip if symbolic.provably_nonnegative(trip, facts) else sympy.Max(0, trip)]
        increments = sdfg.add_array(INCREMENT_PREFIX + loop.label, shape, dtype, transient=True, find_new_name=True)[0]
        rank = sdfg.add_array(RANK_PREFIX + loop.label, shape, dtype, transient=True, find_new_name=True)[0]
        total = sdfg.add_scalar(COUNTER_TOTAL_PREFIX + loop.label, dtype, transient=True, find_new_name=True)[0]
        base = sdfg.find_new_symbol(COUNTER_BASE_PREFIX + loop.label)
        step = sdfg.find_new_symbol(STEP_PREFIX + loop.label)
        sdfg.add_symbol(base, dtype)
        sdfg.add_symbol(step, dtype)
        position = f"{loop.loop_variable} - ({symbolic.symstr(begin)})"

        entry = parent.add_state(f"{loop.label}_counter_entry", is_start_block=parent.start_block is loop)
        for edge in list(parent.in_edges(loop)):
            parent.add_edge(edge.src, entry, edge.data)
            parent.remove_edge(edge)
        exit_state = parent.add_state(f"{loop.label}_counter_exit")
        for edge in list(parent.out_edges(loop)):
            parent.add_edge(exit_state, edge.dst, edge.data)
            parent.remove_edge(edge)

        increments_loop = self.increments_loop(sdfg, match, increments, step, position)
        scan = parent.add_state(f"{loop.label}_counter_scan")
        self.emit_scan_and_count(scan, increments, rank, total, shape)
        parent.add_edge(entry, increments_loop, InterstateEdge(assignments={base: counter}))
        parent.add_edge(increments_loop, scan, InterstateEdge())
        parent.add_edge(scan, loop, InterstateEdge())
        parent.add_edge(loop, exit_state, InterstateEdge(assignments={counter: f"{base} + {total}"}))

        # Phase 3: each iteration starts from its own value of the counter, a symbol of the loop's own: the counter
        # itself stays unwritten, so a read after the loop (QE init_us_2's ``jkb`` over the next species) sees the exit
        own = sdfg.find_new_symbol(f"{counter}_iteration")
        sdfg.add_symbol(own, dtype)
        loop.replace_dict({counter: own})
        start = loop.start_block
        bind = loop.add_state(f"{loop.label}_counter_bind", is_start_block=True)
        loop.add_edge(bind, start, InterstateEdge(assignments={own: f"{base} + {rank}[{position}]"}))
        if not match.cursor_arrays:
            return
        if match.nonnegative:
            self.parallelize(loop, match.cursor_arrays)
            return
        # A negative step moves a later segment back over an earlier one: checked once per run of the loop
        lowest = sdfg.add_scalar(MIN_PREFIX + loop.label, dtype, transient=True, find_new_name=True)[0]
        self.emit_min(scan, increments, lowest, shape)
        specialize_loop_under_condition(
            loop, f"{lowest} >= 0", lambda par_loop, region, owner: self.parallelize(par_loop, match.cursor_arrays)
        )

    def increments_loop(self, sdfg: SDFG, match: CounterMatch, increments: str, step: str, position: str) -> LoopRegion:
        """Phase 1: a copy of the loop without its dataflow and the counter, storing each iteration's increment."""
        loop = match.loop
        copied = copy.deepcopy(loop)
        copied.label = f"{loop.label}_increments"
        loop.parent_graph.add_node(copied, ensure_unique_name=True)
        for state in list(copied.states()):
            keep = writers(state, match.kept)
            state.remove_nodes_from([node for node in state.nodes() if node not in keep])
        source = match.temp or match.counter
        for region in list(copied.all_control_flow_regions()):
            for edge in list(region.edges()):
                assignments = edge.data.assignments
                if not assignments.keys() & (match.derived | {match.counter, source}):
                    continue
                kept: dict[str, str] = {}
                for name, rhs in assignments.items():
                    if name == source and match.multi:
                        kept[step] = f"{step} + ({step_of(match.counter, rhs)})"
                    elif name == source:
                        # Nested, each bump adds its step to the iteration's sum
                        kept[step] = f"{step} + ({match.step})" if match.nested else match.step
                    elif name not in match.derived and name != match.counter:
                        kept[name] = rhs
                edge.data.assignments = kept
                if source not in assignments or match.nested or match.multi:
                    continue
                store = region.add_state(f"{copied.label}_store")
                self.store(store, increments, step, position)
                region.add_edge(edge.src, store, edge.data)
                region.add_edge(store, edge.dst, InterstateEdge())
                region.remove_edge(edge)
        # Symbols of its own (``nh(j)`` copied for a bound): shared with phase 3, they would look live after it
        own = {name for edge in copied.all_interstate_edges() for name in edge.data.assignments} - {step}
        renames = {}
        for name in sorted(own & sdfg.symbols.keys()):
            renames[name] = sdfg.find_new_symbol(name)
            sdfg.add_symbol(renames[name], sdfg.symbols[name])
        copied.replace_dict(renames)
        if match.nested or match.multi:
            # The sum starts at 0 and is stored once the iteration's body is done
            start = copied.start_block
            zero = copied.add_state(f"{copied.label}_sum", is_start_block=True)
            copied.add_edge(zero, start, InterstateEdge(assignments={step: "0"}))
            last = next(block for block in copied.nodes() if copied.out_degree(block) == 0 and block is not zero)
            store = copied.add_state(f"{copied.label}_store")
            self.store(store, increments, step, position)
            copied.add_edge(last, store, InterstateEdge())
            return copied
        if match.every_iteration:
            return copied
        # An iteration that skips the bump adds nothing
        start = copied.start_block
        zero = copied.add_state(f"{copied.label}_zero", is_start_block=True)
        self.store(zero, increments, "0", position)
        copied.add_edge(zero, start, InterstateEdge())
        return copied

    def emit_min(self, state: SDFGState, increments: str, lowest: str, shape: list) -> None:
        """``lowest = min(increments)`` in ``state``, off the scan's read of the increments."""
        read = next(n for n in state.data_nodes() if n.data == increments)
        node = Reduce(name=f"{state.label}_min", wcr="lambda a, b: min(a, b)", axes=[0])
        node.add_in_connector("_in")
        node.add_out_connector("_out")
        state.add_node(node)
        span = subsets.Range([(0, shape[0] - 1, 1)])
        state.add_edge(read, None, node, "_in", Memlet(data=increments, subset=span))
        state.add_edge(
            node, "_out", state.add_write(lowest), None, Memlet(data=lowest, subset=subsets.Range([(0, 0, 1)]))
        )

    def store(self, state: SDFGState, array: str, value: str, position: str) -> None:
        """``array[position] = value`` in ``state``."""
        tasklet = state.add_tasklet(f"{state.label}_value", {}, {"__out"}, f"__out = {value}")
        index = symbolic.pystr_to_symbolic(position)
        state.add_edge(
            tasklet,
            "__out",
            state.add_write(array),
            None,
            Memlet(data=array, subset=subsets.Range([(index, index, 1)])),
        )

    # match

    def match_loop(self, loop: LoopRegion, sdfg: SDFG) -> CompactionMatch | None:
        nest = self.match_nest(loop)
        if nest is None:
            return None  # not a rectangular unit-stride chain of loops down to one guard
        levels, cond_block = nest

        if len(cond_block.branches) != 1 or cond_block.branches[0][0] is None:
            return None  # an else arm appends on a path the mask does not model
        cond_str = cond_block.branches[0][0].as_string.strip()
        branch = cond_block.branches[0][1]

        if not self.body_is_pure(loop, sdfg, levels):
            return None  # break/continue/return, nested SDFG, side effect, WCR or stream

        cursor = self.cursor_increment(loop, branch, levels)
        if cursor is None:
            return None  # not exactly one nest-invariant cursor bump inside the guard
        cursor_name, step = cursor

        through_cursor = self.cursor_accesses(loop, cursor_name, sdfg)[:2]
        if not any(through_cursor):
            return None  # the cursor indexes nothing: a guarded count is a sum, which the reduction lifts take

        if not self.cursor_is_isolated(levels, cursor_name, cond_str):
            return None  # the cursor reaches the bounds / preamble / guard -> mask is not computable

        if self.expression_reads_containers(cond_str, sdfg):
            return None  # the mask tasklet emits the guard as symbol-only code

        for level in levels:
            for blk in level.preamble:
                if isinstance(blk, SDFGState) and self.writes_nontransient(blk, sdfg):
                    return None  # phase 1 and phase 3 both re-run the preamble

        if not self.cursor_arrays_are_isolated(loop, cursor_name, sdfg):
            return None  # in-place compaction / the scatter would race its own input

        if self.cursor_writes_move_with_iteration(loop, levels, cursor_name):
            return None  # e.g. ``b[2*c - i]``: the affine cursor model hides a real collision

        if not self.guard_reads_survive_hoisting(loop, levels, sdfg):
            return None  # hoisting the guard reads ahead of the body writes reorders a dependence

        # Expensive last: model the cursor by an injective affine index and let LoopToMap rule on
        # every dependence this pass does NOT prove itself.
        accumulators = self.affine_cursor_probe(loop, cursor_name, step, levels)
        if accumulators is None:
            return None

        return CompactionMatch(
            root=loop,
            levels=levels,
            parent=loop.parent_graph,
            sdfg=sdfg,
            cond_block=cond_block,
            cond_str=cond_str,
            cursor=cursor_name,
            step=step,
            accumulators=accumulators,
        )

    def is_attached(self, region: AbstractControlFlowRegion, sdfg: SDFG) -> bool:
        """Stale-snapshot guard: an earlier rewrite in this sweep may have detached a whole nest."""
        cur: AbstractControlFlowRegion | None = region
        while cur is not sdfg:
            parent = required(cur).parent_graph
            if parent is None or cur not in parent.nodes():
                return False
            cur = parent
        return True

    def match_nest(self, loop: LoopRegion) -> tuple[tuple[NestLevel, ...], ConditionalBlock] | None:
        """Walk down a rectangular chain of unit-stride loops to the single guard."""
        levels: list[NestLevel] = []
        outer_vars: list[str] = []
        cur = loop
        while True:
            if cur.pinned_by:
                return None  # an earlier pass pinned this loop; honour it
            start, trip = self.loop_extent(cur)
            if start is None:
                return None  # unanalyzable bounds or non-unit stride -> mask indexing would be wrong
            if any(name in outer_vars for name in symbolic.symlist([start, trip])):
                return None  # non-rectangular: the level has no constant extent to give mask a shape
            chain = self.body_chain(cur)
            if chain is None:
                return None  # branching loop body -> the guard is not the only append path
            guards = [b for b in chain if isinstance(b, ConditionalBlock)]
            inner = [b for b in chain if isinstance(b, LoopRegion) and b.loop_variable]
            if len(guards) == 1 and not inner:
                child: ControlFlowBlock = guards[0]
            elif not guards and len(inner) == 1:
                child = inner[0]
            else:
                return None  # zero or several guards, or a level that both loops and guards
            pos = chain.index(child)
            tail = tuple(chain[pos + 1 :])
            if isinstance(child, LoopRegion) and not all(
                isinstance(blk, SDFGState) and blk.number_of_nodes() == 0 for blk in tail
            ):
                return None  # phase 1 keeps an outer level's tail and would run its effects twice
            levels.append(NestLevel(loop=cur, start=start, trip=trip, preamble=chain[:pos], child=child, tail=tail))
            # A bound assigned in this level's preamble varies per iteration just as its iterator does
            outer_vars += [cur.loop_variable, *(k for e in cur.edges() for k in e.data.assignments)]
            if isinstance(child, ConditionalBlock):
                return tuple(levels), child
            cur = child

    def nest_index(
        self, levels: tuple[NestLevel, ...], loops: list[LoopRegion], iterator_dtypes: list[dtypes.typeclass]
    ) -> list[symbolic.SymbolicType]:
        """The origin-shifted iteration vector, one component per level, SYMBOLIC."""
        return [
            symbolic.symbol(loop.loop_variable, dtype) - level.start
            for level, loop, dtype in zip(levels, loops, iterator_dtypes)
        ]

    def point_subset(self, index: list[symbolic.SymbolicType]) -> subsets.Range:
        """One point of a shaped buffer. ``Range`` keeps an already-symbolic bound verbatim."""
        return subsets.Range([(comp, comp, 1) for comp in index])

    def loop_extent(self, loop: LoopRegion) -> tuple[symbolic.SymbolicType | None, symbolic.SymbolicType | None]:
        """Return ``(start, trip)`` for a unit-stride loop, ``(None, None)`` otherwise."""
        start = loop_analysis.get_init_assignment(loop)
        end = loop_analysis.get_loop_end(loop)
        stride = loop_analysis.get_loop_stride(loop)
        if start is None or end is None or stride is None:
            return None, None
        if symbolic.simplify(stride - 1) != 0:
            return None, None
        return start, symbolic.simplify(end - start + 1)

    def body_chain(self, loop: LoopRegion) -> list[ControlFlowBlock] | None:
        """Return the loop body as a linear chain of blocks, or ``None`` if it branches."""
        blocks = loop.nodes()
        if not blocks:
            return None
        chain: list[ControlFlowBlock] = [loop.start_block]
        seen = {id(loop.start_block)}
        while True:
            out = loop.out_edges(chain[-1])
            if not out:
                break
            if len(out) != 1 or len(loop.in_edges(out[0].dst)) != 1:
                return None  # a fork or a join -> not a single path through the body
            nxt = out[0].dst
            if id(nxt) in seen:
                return None  # a cycle inside the body region
            seen.add(id(nxt))
            chain.append(nxt)
        if len(chain) != len(blocks):
            return None  # unreachable blocks -> the chain does not describe the whole body
        return chain

    def body_is_pure(self, loop: LoopRegion, sdfg: SDFG, levels: tuple[NestLevel, ...]) -> bool:
        """Reject anything phase 1's re-execution or phase 3's reordering could break."""
        for blk in loop.all_control_flow_blocks(recursive=False):
            if isinstance(blk, (BreakBlock, ContinueBlock, ReturnBlock)):
                return False
        rerun = {id(state) for state in self.preamble_states(levels)}
        for state in loop.states():
            for node in state.nodes():
                if isinstance(node, nodes.NestedSDFG):
                    return False  # opaque body; purity and dependences are not analyzable here
                if isinstance(node, nodes.CodeNode) and node.has_side_effects(sdfg):
                    return False
            for edge in state.edges():
                if edge.data.is_empty():
                    continue
                if edge.data.wcr is not None and id(state) in rerun:
                    return False  # phase 1 re-runs the preamble: the accumulation would happen twice
                desc = sdfg.arrays.get(edge.data.data)
                if isinstance(desc, data.Stream):
                    return False  # stream push order is observable
        return True

    def cursor_increment(
        self, loop: LoopRegion, branch: ControlFlowRegion, levels: tuple[NestLevel, ...]
    ) -> tuple[str, symbolic.SymbolicType] | None:
        """Find the unique ``c = c + K`` interstate assignment; it must live inside ``branch``."""
        assigned: dict[str, int] = {}
        bumps: list[tuple[str, symbolic.SymbolicType, bool]] = []
        # all_interstate_edges descends into nested guards and loops
        on_path = self.body_chain(branch) is not None
        branch_edges = {id(e) for e in branch.edges() if on_path and e.data.is_unconditional()}
        for edge in loop.all_interstate_edges(recursive=False):
            inside = id(edge) in branch_edges
            for name, rhs in edge.data.assignments.items():
                assigned[name] = assigned.get(name, 0) + 1
                expr = symbolic.pystr_to_symbolic(rhs)
                sym = symbolic.pystr_to_symbolic(name)
                # membership and the subtraction both go through identity, so equalize first
                expr, sym = symbolic.equalize_symbols_across(expr, sym)
                if sym not in expr.free_symbols:
                    continue
                bumps.append((name, symbolic.simplify(as_expr(expr) - as_expr(sym)), inside))
        if len(bumps) != 1:
            return None  # zero or several carried cursors -> no single closed form
        name, step, inside = bumps[0]
        if not inside:
            return None  # a bump outside the guard advances on non-taken iterations too
        if assigned[name] != 1:
            return None  # the cursor is assigned elsewhere in the loop as well
        if step == 0:
            return None  # a zero bump is not an append cursor
        invariant = {*(level.loop.loop_variable for level in levels), *assigned}
        if any(str(s) in invariant for s in as_basic(step).free_symbols):
            return None  # a data-dependent or iteration-dependent step breaks c_in + K*rank[i]
        return name, step

    def cursor_is_isolated(self, levels: tuple[NestLevel, ...], cursor: str, cond_str: str) -> bool:
        """The mask must be computable without the cursor, at every level of the nest."""
        meta = [cond_str]
        for level in levels:
            meta += [
                level.loop.loop_condition.as_string,
                required(level.loop.init_statement).as_string,
                required(level.loop.update_statement).as_string,
            ]
        for code in meta:
            if cursor in self.expression_names(code):
                return False
        for level in levels:
            for blk in level.preamble:
                if isinstance(blk, SDFGState) and cursor in blk.free_symbols:
                    return False
            for blk in [*level.preamble, level.child]:
                for edge in level.loop.in_edges(blk):
                    for rhs in edge.data.assignments.values():
                        if cursor in self.expression_names(rhs):
                            return False
            # A tail runs on every iteration, after the guard: on a non-taken one the cursor names the slot of
            # the next taken iteration, so a tail access through it would collide with that iteration's append.
            for blk in level.tail:
                if cursor in blk.free_symbols:
                    return False
                for edge in level.loop.in_edges(blk):
                    if cursor in edge.data.used_symbols(all_symbols=True, union_lhs_symbols=True):
                        return False
        return True

    def cursor_arrays_are_isolated(self, loop: LoopRegion, cursor: str, sdfg: SDFG) -> bool:
        """Cursor-indexed arrays must be write-only-through-the-cursor, or read-only."""
        cursor_written, cursor_read, plain_written, read = self.cursor_accesses(loop, cursor, sdfg)
        for name in cursor_written:
            if name in read or name in cursor_read:
                return False  # in-place compaction: the parallel scatter races its own input
            if name in plain_written:
                return False  # a second, non-cursor write to the compaction target
        for name in cursor_read:
            if name in plain_written:
                return False  # the gathered source is rewritten inside the loop
        return True

    def cursor_accesses(
        self, loop: LoopRegion, cursor: str, sdfg: SDFG
    ) -> tuple[dict[str, int], dict[str, int], dict[str, int], dict[str, int]]:
        """Access counts per container in ``loop``: written through ``cursor``, read through it, written
        otherwise, read otherwise."""
        cursor_written: dict[str, int] = {}
        cursor_read: dict[str, int] = {}
        plain_written: dict[str, int] = {}
        read: dict[str, int] = {}
        for state in loop.states():
            for edge in state.edges():
                if edge.data.is_empty() or edge.data.data is None:
                    continue
                # An access-node destination is written at its own side of the memlet, which for a copy between two
                # access nodes is the other subset (``Z[i] -> Z[c]`` writes ``Z[c]``); its source is read at the other.
                accesses = []
                if isinstance(edge.dst, nodes.AccessNode):
                    accesses.append((edge.dst.data, edge.data.get_dst_subset(edge, state), True))
                    if isinstance(edge.src, nodes.AccessNode):
                        accesses.append((edge.src.data, edge.data.get_src_subset(edge, state), False))
                else:
                    accesses.append((edge.data.data, edge.data.subset, False))
                for name, sub, writes in accesses:
                    uses_cursor = cursor in {str(s) for s in required(sub).free_symbols}
                    target = (
                        (cursor_written if uses_cursor else plain_written)
                        if writes
                        else (cursor_read if uses_cursor else read)
                    )
                    target[name] = target.get(name, 0) + 1
        # Interstate edges and branch conditions read data too
        for memlet in self.meta_reads(loop, sdfg):
            uses_cursor = cursor in {str(s) for s in required(memlet.subset).free_symbols}
            target = cursor_read if uses_cursor else read
            target[memlet.data] = target.get(memlet.data, 0) + 1
        return cursor_written, cursor_read, plain_written, read

    def cursor_writes_move_with_iteration(self, loop: LoopRegion, levels: tuple[NestLevel, ...], cursor: str) -> bool:
        """Does a cursor-indexed write also read a symbol that changes from one iteration to the next?"""
        moving = {level.loop.loop_variable for level in levels}
        for edge in loop.all_interstate_edges():
            moving.update(edge.data.assignments.keys())
        moving.discard(cursor)
        for state in loop.states():
            for edge in state.edges():
                if edge.data.is_empty() or edge.data.data is None:
                    continue
                # A copy named after its source writes its destination at the other subset
                if not isinstance(edge.dst, nodes.AccessNode):
                    continue
                written = edge.data.get_dst_subset(edge, state)
                if written is None:
                    continue
                names = {str(sym) for sym in written.free_symbols}
                if cursor in names and names & moving:
                    return True
        return False

    def guard_reads_survive_hoisting(self, loop: LoopRegion, levels: tuple[NestLevel, ...], sdfg: SDFG) -> bool:
        """Phase 1 runs every guard read before every body write; that must not reorder a dependence."""
        guard_reads: dict[str, list[subsets.Subset]] = {}
        for level in levels:
            for blk in [*level.preamble, level.child]:
                for edge in level.loop.in_edges(blk):
                    for read in edge.data.get_read_memlets(sdfg.arrays):
                        guard_reads.setdefault(read.data, []).append(read.subset)
            for blk in level.preamble:
                if not isinstance(blk, SDFGState):
                    continue
                for node in blk.data_nodes():
                    for edge in blk.out_edges(node):
                        if edge.data.is_empty():
                            continue
                        # A copy named after its destination reads its source at the other subset, or all of it
                        read = edge.data.get_src_subset(edge, blk)
                        if read is None:
                            read = subsets.Range.from_array(sdfg.arrays[node.data])
                        guard_reads.setdefault(node.data, []).append(read)
        if not guard_reads:
            return True
        loop_vars = [symbolic.pystr_to_symbolic(level.loop.loop_variable) for level in levels]
        for state in loop.states():
            for edge in state.edges():
                if edge.data.is_empty() or edge.data.data is None:
                    continue
                if not isinstance(edge.dst, nodes.AccessNode):
                    continue
                name = edge.dst.data
                if name not in guard_reads:
                    continue
                written = edge.data.get_dst_subset(edge, state)
                # Reads of an array the body never writes hoist freely, at as many points as they like
                if written is None or any(read != written for read in guard_reads[name]):
                    return False  # the body overwrites an element the guard read at another index
                if not self.subset_is_injective_point(written, loop_vars):
                    return False  # two iterations share the element -> the hoist changes the value read
        return True

    def subset_is_injective_point(self, subset: subsets.Subset, loop_vars: list[symbolic.SymbolicType]) -> bool:
        """A single point that is an injective affine image of the nest's iteration vector."""
        if not isinstance(subset, subsets.Range):
            return False
        carried: list[symbolic.SymbolicType] = []
        for begin, end, step in subset.ranges:
            if symbolic.simplify(begin - end) != 0 or symbolic.simplify(step - 1) != 0:
                return False
            # local, not a rebind of loop_vars: this runs per range, and re-equalizing the outer list
            # against a different begin each time could change which instance is kept.
            begin, *here_vars = symbolic.equalize_symbols_across(begin, *loop_vars)
            here = [var for var in here_vars if var in begin.free_symbols]
            if not here:
                continue
            if len(here) != 1:
                return False  # two iterators in one index -> not separably injective
            lead = begin.coeff(here[0], 1)
            if symbolic.simplify(begin - (lead * here[0] + begin.coeff(here[0], 0))) != 0:
                return False  # non-affine in the loop variable
            if not required(lead).is_Integer or lead == 0:
                return False
            carried.append(here[0])
        # by name: carried holds equalized instances, loop_vars the originals
        return all(sum(1 for var in carried if str(var) == str(outer)) == 1 for outer in loop_vars)

    def affine_cursor_probe(
        self, loop: LoopRegion, cursor: str, step: symbolic.SymbolicType, levels: tuple[NestLevel, ...]
    ) -> frozenset[str] | None:
        """Ask ``LoopToMap`` about the residual body with the cursor modelled as an injective affine index."""
        outer = levels[0]
        closed = {cursor: step * (symbolic.pystr_to_symbolic(outer.loop.loop_variable) - outer.start)}
        probe = LoopLift()
        while not loop_parallelizes(loop, probe, closed_forms=closed):
            refusal = probe.last_refusal
            name = None if refusal is None else refusal.container
            if (
                name is None
                or name in probe.assume_wcr
                or refusal.kind is not Refusal.NON_UNIQUE_WRITE
                or any(node.data == name for state in self.preamble_states(levels) for node in state.data_nodes())
                or not only_read_modify_written(loop, name)
                or not all_convertible(loop, {name})
            ):
                return None
            probe.assume_wcr = probe.assume_wcr | {name}
        return probe.assume_wcr

    def preamble_states(self, levels: tuple[NestLevel, ...]) -> list[SDFGState]:
        """The states of every level's preamble: what phase 1 runs as well as phase 3."""
        return [
            state
            for level in levels
            for blk in level.preamble
            for state in ([blk] if isinstance(blk, SDFGState) else blk.states())
        ]

    # match helpers

    def meta_reads(self, loop: LoopRegion, sdfg: SDFG) -> list[mm.Memlet]:
        """Every data read outside dataflow: interstate assignments/conditions and branch guards."""
        out: list[mm.Memlet] = []
        for region in loop.all_control_flow_regions():
            for edge in region.edges():
                out.extend(edge.data.get_read_memlets(sdfg.arrays))
            if isinstance(region, ConditionalBlock):
                out.extend(region.get_meta_read_memlets(sdfg.arrays))
        return out

    def expression_names(self, code: str) -> list[str]:
        """Every bare identifier in a Python expression / statement."""
        if not code:
            return []
        return [n.id for n in ast.walk(ast.parse(code, mode="exec")) if isinstance(n, ast.Name)]

    def expression_reads_containers(self, code: str, sdfg: SDFG) -> bool:
        return any(name in sdfg.arrays for name in self.expression_names(code))

    def writes_nontransient(self, state: SDFGState, sdfg: SDFG) -> bool:
        for node in state.data_nodes():
            if state.in_degree(node) == 0:
                continue
            desc = sdfg.arrays.get(node.data)
            if desc is not None and not desc.transient:
                return True
        return False

    # rewrite

    def rank_shape(self, m: CompactionMatch) -> list[symbolic.SymbolicType]:
        """One extent per level; a level past its end runs nothing, but an array sized by its bare count would be negative."""
        facts = SymbolResolver().facts_at(m.parent)
        return [
            level.trip if symbolic.provably_nonnegative(level.trip, facts) else sympy.Max(0, level.trip)
            for level in m.levels
        ]

    def count_width(self, m: CompactionMatch) -> dtypes.typeclass:
        """The rank dtype: 32-bit when the reach ``K * iterations`` provably fits it, else 64-bit. One nest either
        way, never a runtime choice between two copies."""
        reach = m.step * sympy.Mul(*self.rank_shape(m))
        fits = symbolic.provably_le(reach, NARROW_COUNT_LIMIT, SymbolResolver().facts_at(m.parent))
        return NARROW_COUNT_DTYPE if fits else COUNT_DTYPE

    def rewrite(
        self, m: CompactionMatch, resolver: scopes.ScopedSymbolResolver, count_dtype: dtypes.typeclass = COUNT_DTYPE
    ) -> None:
        sdfg, parent, root = m.sdfg, m.parent, m.root
        # Read before anything is added: the phase copies rename each level's iterator, and a
        # rename must carry the dtype the ORIGINAL level declares, level by level.
        iterator_dtypes = [self.iterator_dtype(level.loop, sdfg, resolver) for level in m.levels]
        # A nest's buffers span its outer levels only: an iteration space-long mask (dbcsr's block pairs) outgrows
        # the device; each outer iteration walks the innermost level in order from its own rank.
        shape = self.rank_shape(m)[: max(1, len(m.levels) - 1)]
        mask_dtype = count_dtype if len(m.levels) > 1 else MASK_DTYPE
        targets = frozenset(self.cursor_accesses(root, m.cursor, sdfg)[0])
        mask_name = sdfg.add_array(MASK_PREFIX + root.label, shape, mask_dtype, transient=True, find_new_name=True)[0]
        idx_name, _ = sdfg.add_array(IDX_PREFIX + root.label, shape, count_dtype, transient=True, find_new_name=True)
        total_name, _ = sdfg.add_scalar(TOTAL_PREFIX + root.label, count_dtype, transient=True, find_new_name=True)
        base_sym = BASE_PREFIX + root.label
        while base_sym in sdfg.symbols:
            base_sym += "_"
        sdfg.add_symbol(base_sym, sdfg.symbols.get(m.cursor, COUNT_DTYPE))

        in_edges = list(parent.in_edges(root))
        out_edges = list(parent.out_edges(root))
        was_start = parent.start_block is root

        entry = parent.add_state(root.label + "_compaction_entry", is_start_block=was_start)
        mask_nest = self.clone_loop(m, "_compaction_mask")
        scan = parent.add_state(root.label + "_compaction_scan")
        scatter_nest = self.clone_loop(m, "_compaction_scatter")
        exit_state = parent.add_state(root.label + "_compaction_exit")
        self.build_mask_loop(m, mask_nest, mask_name, iterator_dtypes)
        self.build_scatter_loop(m, scatter_nest, idx_name, base_sym, iterator_dtypes)

        parent.add_edge(entry, mask_nest, dace.InterstateEdge(assignments={base_sym: m.cursor}))
        parent.add_edge(mask_nest, scan, dace.InterstateEdge())
        parent.add_edge(scan, scatter_nest, dace.InterstateEdge())
        live_out = f"({base_sym}) + ({symbolic.symstr(m.step)}) * {total_name}"
        parent.add_edge(scatter_nest, exit_state, dace.InterstateEdge(assignments={m.cursor: live_out}))

        self.emit_scan_and_count(scan, mask_name, idx_name, total_name, shape)

        for edge in in_edges:
            parent.remove_edge(edge)
            parent.add_edge(edge.src, entry, edge.data)
        for edge in out_edges:
            parent.remove_edge(edge)
            parent.add_edge(exit_state, edge.dst, edge.data)
        parent.remove_node(root)

        self.parallelize_phases(mask_nest, sdfg)
        # The updates the probe took as WCR; only phase 3 runs them (phase 1 dropped them with the guard and tail).
        for name in sorted(m.accumulators):
            convert_updates(scatter_nest, name)
        self.parallelize_phases(scatter_nest, sdfg, targets)
        # Symbols, descriptors, regions and interstate edges all changed
        resolver.invalidate_sdfg(sdfg)

    def clone_loop(self, m: CompactionMatch, suffix: str) -> LoopRegion:
        """Copy the matched nest into the parent region; ownership is what makes it editable."""
        loop = copy.deepcopy(m.root)
        loop.label = m.root.label + suffix
        m.parent.add_node(loop, ensure_unique_name=True)
        own_scratch(loop, m.root, m.sdfg)
        return loop

    def clone_path(self, m: CompactionMatch, root: LoopRegion) -> tuple[list[LoopRegion], ControlFlowBlock]:
        """Re-find the nest levels and the guard inside a clone -- identity does not survive the copy."""
        loops = [root]
        while len(loops) < len(m.levels):
            loops.append(next(b for b in loops[-1].nodes() if isinstance(b, LoopRegion) and b.loop_variable))
        guard = next(b for b in loops[-1].nodes() if b.label == m.cond_block.label)
        return loops, guard

    def iterator_dtype(self, loop: LoopRegion, sdfg: SDFG, resolver: scopes.ScopedSymbolResolver) -> dtypes.typeclass:
        """The dtype ``loop``'s iterator is declared with."""
        body = next(iter(loop.states()), None)
        if body is not None:
            scoped = resolver.tabulate(body)[None].get(loop.loop_variable)
            if scoped is not None:
                return scoped
        return resolver.resolve_dtype(loop.loop_variable, sdfg)

    def rename_iterator(self, loop: LoopRegion, sdfg: SDFG, suffix: str) -> str:
        """Give a phase copy its own iterator: LoopToMap refuses a counter another block still names."""
        new_name = f"compaction_it_{suffix}"
        while new_name in sdfg.symbols or new_name in sdfg.arrays:
            new_name += "_"
        repl = {loop.loop_variable: new_name}
        loop.replace_meta_accesses(repl)
        loop.replace_dict(repl)
        loop.loop_variable = new_name
        return new_name

    def build_mask_loop(
        self, m: CompactionMatch, root: LoopRegion, mask_name: str, iterator_dtypes: list[dtypes.typeclass]
    ) -> None:
        """Phase 1: the nest with its guard replaced by a store of the guard's value."""
        loops, guard = self.clone_path(m, root)
        for loop, dtype in zip(loops, iterator_dtypes):
            self.rename_iterator(loop, m.sdfg, loop.label)
        # The clone's guard carries the renamed iterators; ``m.cond_str`` still names the original ones.
        cond_str = guard.branches[0][0].as_string.strip()
        inner = loops[-1]
        store = inner.add_state(root.label + "_store", is_start_block=inner.start_block is guard)
        for edge in list(inner.in_edges(guard)):
            inner.remove_edge(edge)
            inner.add_edge(edge.src, store, edge.data)
        for block in [b for b in inner.nodes() if b is not store and self.reaches(inner, guard, b)]:
            inner.remove_node(block)
        index = self.nest_index(m.levels, loops, iterator_dtypes)
        if len(loops) == 1:
            tasklet = store.add_tasklet(root.label + "_mask", {}, {"__out"}, f"__out = ({cond_str})")
            write = store.add_write(mask_name)
            store.add_edge(tasklet, "__out", write, None, mm.Memlet(data=mask_name, subset=self.point_subset(index)))
            return
        # A nest's mask counts the innermost level's taken iterations, from zero on entry to that level.
        point = self.point_subset(index[:-1])
        outer = loops[-2]
        zero = outer.add_state_before(inner, root.label + "_zero", is_start_block=outer.start_block is inner)
        init = zero.add_tasklet(root.label + "_zero", {}, {"__out"}, "__out = 0")
        zero.add_edge(
            init, "__out", zero.add_write(mask_name), None, mm.Memlet(data=mask_name, subset=copy.deepcopy(point))
        )
        tasklet = store.add_tasklet(root.label + "_mask", {"__in"}, {"__out"}, f"__out = __in + ({cond_str})")
        store.add_edge(
            store.add_read(mask_name), None, tasklet, "__in", mm.Memlet(data=mask_name, subset=copy.deepcopy(point))
        )
        store.add_edge(tasklet, "__out", store.add_write(mask_name), None, mm.Memlet(data=mask_name, subset=point))

    def build_scatter_loop(
        self,
        m: CompactionMatch,
        root: LoopRegion,
        idx_name: str,
        base_sym: str,
        iterator_dtypes: list[dtypes.typeclass],
    ) -> None:
        """Phase 3: the nest verbatim, with the cursor rebound from the scan on the guard's in-edge; in a nest, on the
        innermost loop's in-edge, which the guard's own bump then carries through that loop."""
        loops, guard = self.clone_path(m, root)
        for loop, dtype in zip(loops, iterator_dtypes):
            self.rename_iterator(loop, m.sdfg, loop.label)
        guard_edges = list(loops[-1].in_edges(guard))
        if len(guard_edges) == 1 and not FactsAnalysis.starts(loops[-1], guard):
            replace_in_codeblock(guard.branches[0][0], guard_edges[0].data.assignments)
        inner, target = (loops[-1], guard) if len(loops) == 1 else (loops[-2], loops[-1])
        # An interstate assignment IS text
        index = self.nest_index(m.levels, loops, iterator_dtypes)[: max(1, len(loops) - 1)]
        binding = f"({base_sym}) + ({symbolic.symstr(m.step)}) * {idx_name}[{', '.join(map(symbolic.symstr, index))}]"
        edges = inner.in_edges(target)
        if not edges:
            # No preamble: the guard is the body's first block, so there is no edge to bind on.
            bind = inner.add_state(root.label + "_bind", is_start_block=True)
            inner.add_edge(bind, target, dace.InterstateEdge(assignments={m.cursor: binding}))
            return
        for edge in edges:
            edge.data.assignments[m.cursor] = binding

    def reaches(self, region: AbstractControlFlowRegion, src: ControlFlowBlock, dst: ControlFlowBlock) -> bool:
        """True if ``dst`` is ``src`` or lies downstream of it in ``region``."""
        frontier = [src]
        seen = {id(src)}
        while frontier:
            block = frontier.pop()
            if block is dst:
                return True
            for edge in region.out_edges(block):
                if id(edge.dst) not in seen:
                    seen.add(id(edge.dst))
                    frontier.append(edge.dst)
        return False

    def emit_scan_and_count(
        self, state: SDFGState, mask: str, rank: str, total: str, shape: list[symbolic.SymbolicType]
    ) -> None:
        """Phase 2: ``rank = exclusive_scan(mask)`` and ``total = sum(mask)``, off one mask read."""
        read = state.add_read(mask)
        span = subsets.Range([(0, extent - 1, 1) for extent in shape])

        scan = Scan(name=state.label + "_scan", op=ScanOp.SUM, exclusive=True, identity=0)
        state.add_node(scan)
        state.add_edge(read, None, scan, INPUT_CONNECTOR_NAME, mm.Memlet(data=mask, subset=copy.deepcopy(span)))
        state.add_edge(
            scan, OUTPUT_CONNECTOR_NAME, state.add_write(rank), None, mm.Memlet(data=rank, subset=copy.deepcopy(span))
        )

        count = Reduce(name=state.label + "_count", wcr="lambda a, b: a + b", axes=list(range(len(shape))), identity=0)
        count.add_in_connector("_in")
        count.add_out_connector("_out")
        state.add_node(count)
        state.add_edge(read, None, count, "_in", mm.Memlet(data=mask, subset=copy.deepcopy(span)))
        state.add_edge(
            count, "_out", state.add_write(total), None, mm.Memlet(data=total, subset=subsets.Range([(0, 0, 1)]))
        )

    def parallelize_phases(self, loop: LoopRegion, sdfg: SDFG, targets: frozenset[str] = frozenset()) -> None:
        """Best effort -- the three-phase form is correct whether or not the phases become Maps."""
        # A scalar each iteration writes before it reads becomes private
        parallelize_loop(sdfg, loop, contract_arrays=targets, expand_buffers=True)


def own_scratch(copy_: LoopRegion, original: LoopRegion, sdfg: SDFG) -> None:
    """Give ``copy_``, a deep copy of ``original`` placed in the graph, its own copy of every transient that only
    ``original`` accesses."""
    inside = {node.data for state in original.states() for node in state.data_nodes()}
    outside: set[str] = set()
    for state in sdfg.states():
        if not within(state, original) and not within(state, copy_):
            outside |= {node.data for node in state.data_nodes()}
    for region in sdfg.all_control_flow_regions():
        if all(region is not mine and not within(region, mine) for mine in (original, copy_)):
            for edge in region.edges():
                outside |= edge.data.free_symbols
    names = sorted(
        name
        for name in inside - outside
        if sdfg.arrays[name].transient and not isinstance(sdfg.arrays[name], data.View)
    )
    renames = {name: sdfg.add_datadesc(name, copy.deepcopy(sdfg.arrays[name]), find_new_name=True) for name in names}
    if renames:
        copy_.replace_dict(renames)


def within(block: ControlFlowBlock, region: AbstractControlFlowRegion) -> bool:
    """Whether ``region`` encloses ``block`` in ``block``'s own SDFG."""
    parent = block.parent_graph
    while isinstance(parent, AbstractControlFlowRegion) and not isinstance(parent, SDFG):
        if parent is region:
            return True
        parent = parent.parent_graph
    return False
