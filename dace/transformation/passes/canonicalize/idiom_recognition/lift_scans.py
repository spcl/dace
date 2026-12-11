# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""One scan lift over a carried value: every loop prefix a later iteration reads becomes a scan.

A loop whose carried value is read inside the loop (each iteration needs the prefix) becomes ONE of: a `Scan` node
(associative operator, inclusive or exclusive), a `StateScan` node (finite or GF(2)-affine state), or a stream
compaction (mask, exclusive scan of the mask, guarded scatter). A counter `c = c + s(i)` is an exclusive scan of the
increments.
"""

import ast
import copy
from typing import Any, NamedTuple

import sympy

import dace
from dace import SDFG, InterstateEdge, data, dtypes, properties, subsets, symbolic
from dace import memlet as mm
from dace.libraries.standard.nodes.reduce import Reduce
from dace.libraries.standard.nodes.scan import INPUT_CONNECTOR_NAME, OUTPUT_CONNECTOR_NAME, Scan, ScanOp
from dace.memlet import Memlet
from dace.optionals import required
from dace.ordered import OrderedSet
from dace.sdfg import nodes
from dace.sdfg.narrowing import as_basic, as_expr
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
)
from dace.libraries.standard.nodes.state_scan import INIT_CONNECTOR, OUT_CONNECTOR, StateScan, StateScanKind
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.interstate.loop_to_map import LoopLift, Refusal
from dace.transformation.passes.analysis import loop_analysis, scopes
from dace.transformation.passes.analysis.loop_analysis import get_init_assignment, get_loop_end, get_loop_stride
from dace.transformation.passes.analysis.recurrence import carried_fold
from dace.transformation.passes.buffer_expansion import BufferExpansion
from dace.transformation.passes.canonicalize.idiom_recognition.carried import all_convertible, convert_updates
from dace.transformation.passes.canonicalize.idiom_recognition.candidates import candidate_loops
from dace.transformation.passes.canonicalize.idiom_recognition.carried import (
    Carried,
    ScanRow,
    carried_values,
    classify_scan,
)
from dace.transformation.passes.canonicalize.idiom_recognition.lift_break_to_find_first import (
    linear_chain,
    names_in,
    written_data,
)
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
from dace.transformation import transformation as xf
from dace.transformation.passes.analysis import loop_analysis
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
def lift_state_scan(loop: LoopRegion, node: StateScan, found: StepSlice) -> None:
    """Replace ``loop``'s carried state by ``node``, in a state in front of it."""
    sdfg = loop.sdfg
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
    parent.add_state_after(loop, f"{loop.label}_end_state", assignments={found.symbol: f"{sequence}[{last}]"})
    sdfg.reset_cfg_list()


@properties.make_properties
@transformation.explicit_cf_compatible
class LiftScans(ppl.Pass):
    """Classify every loop-carried value into its scan row; lift the FINITE_STATE, COUNTER and COMPACTION rows.

    The FINITE_STATE row (ticket 13-S3): a proven-finite or GF(2)-affine carried state becomes a ``StateScan``
    (``finite_state`` slices and proves the step, else ``gf2_state`` proves it GF(2)-affine; the proof
    decides, as the member pass did, since ``classify_scan`` misses interstate-symbol states).
    The COUNTER row (ticket 13-S1): a carried counter becomes an exclusive scan of its increments. The
    COMPACTION row (ticket 13-S2): a guarded append becomes a mask, an exclusive scan and a guarded scatter.
    The other rows decide only until their S-ticket wires them in. Each pipeline call site selects the rows it
    owns (``lift_counter``/``lift_compaction``, both on by default for standalone use): the counter runs at
    ingest, while the counter is still a symbol, and the compaction runs among the recognizers, after the
    preprocessing its matcher needs and before the chunking that consumes its mask/scan form. The parameters mirror
    :func:`~dace.transformation.passes.canonicalize.idiom_recognition.recognize.recurrence_recognizers`.
    """

    CATEGORY: str = "Canonicalization"

    interchange_carry_with_map = properties.Property(
        dtype=bool,
        default=True,
        desc=(
            "If True, also detect the Map-wrapped carry shape (outer carry-axis "
            "``LoopRegion`` whose body holds the carry inside a Map) and lift it via "
            "loop interchange. Off in ``LoopToScan``; on here once the 13-S tickets "
            "take that member's call site."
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

    lift_compaction = properties.Property(
        dtype=bool,
        default=True,
        desc="Lift the COMPACTION row (a guarded append as mask, exclusive scan and guarded scatter).",
    )

    #: The container the last phase-3 probe refused on, a scratch array :meth:`split_scratch` may give the loop.
    held_on: str | None = None

    def __init__(
        self,
        interchange_carry_with_map: bool = True,
        target: str = "cpu",
        lift_counter: bool = True,
        lift_compaction: bool = True,
        only: list[LoopRegion] | None = None,
    ) -> None:
        super().__init__()
        self.interchange_carry_with_map = interchange_carry_with_map
        self.target = target
        self.lift_counter = lift_counter
        self.lift_compaction = lift_compaction
        # When given, only these loops are candidates (the segments a split left behind).
        self._only = only

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: how many loops the FINITE_STATE, COUNTER or COMPACTION rows lifted, or ``None``."""
        if self._only is not None and not self._only:
            return None
        # The FINITE_STATE row: the carried analysis only sees dataflow carries, while finite/GF(2) states are
        # interstate symbols (branchy steps, inner-loop steps): the proof in ``scan_node`` is the row's matcher.
        loops = [entry.loop for entry in candidate_loops(sdfg, pipeline_results)]
        if self._only is not None:
            only = {id(loop) for loop in self._only}
            loops = [loop for loop in loops if id(loop) in only]
        lifted = 0
        for loop in loops:
            made = scan_node(loop)
            if made is None:
                continue
            lift_state_scan(loop, made[0], made[1])
            lifted += 1
        planned = self.scan_plan(sdfg, pipeline_results)
        rows = {row for _, _, row in planned}
        # The COUNTER row: an exclusive scan of the increments. The plan only sees dataflow carries, while pipeline
        # counters are interstate symbols the frontend bumps on an edge (ticket 13-C): an empty plan, or a loop the
        # plan cannot see, still runs the take-over lift. The gate below is a pure no-op skip for the counter driver
        # only: no loop matches the lift and none reaches its segment probe, so running it would change nothing. The
        # COMPACTION row below is not gated on the plan: the carried analysis misses the pipeline shape (the prefix
        # folds the scatter's tasklet into a direct copy, which ``carried_values`` needs a tasklet to see), so gating
        # it on the plan misses every real compaction until the analysis covers copies.
        if self.lift_counter and (ScanRow.COUNTER in rows or not planned or self.counter_shapes(sdfg)):
            # A lifted loop's body moves into a map's nested SDFG: its inner counters (QE's ``ijh`` per species) lift next round
            for round_number in range(MAX_ROUNDS):
                lifted_now = 0
                for sd in list(sdfg.all_sdfgs_recursive()):
                    for loop in [r for r in sd.all_control_flow_regions() if isinstance(r, LoopRegion)]:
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
        return lifted or None

    def counter_shapes(self, sdfg: SDFG) -> bool:
        """Whether any loop matches the counter lift or reaches its segment probe. Reads only.

        The plan only sees dataflow carries, so this replays the lift's own refusal checks (the named match
        predicates) to find the interstate-symbol counters the plan cannot see. A loop that sets ``held_on``
        reaches the segment probe, where the driver may split a shared scratch even without lifting.
        """
        for sd in list(sdfg.all_sdfgs_recursive()):
            for loop in [r for r in sd.all_control_flow_regions() if isinstance(r, LoopRegion)]:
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
        planned: list[tuple[LoopRegion, Carried, ScanRow]] = []
        for entry in candidate_loops(sdfg, pipeline_results):
            loop = entry.loop
            if not loop.loop_variable:
                continue
            values = carried_values(loop)
            for value in values:
                row = classify_scan(value)
                if row is not None:
                    planned.append((loop, value, row))
        return planned

    def match(self, sdfg: SDFG, loop: LoopRegion) -> CounterMatch | None:
        """The match for ``loop``, or ``None`` when it is not the pattern or the lift is not sound."""
        if not loop.loop_variable or loop.inverted or get_loop_stride(loop) != 1:
            return None
        if get_init_assignment(loop) is None or get_loop_end(loop) is None:
            return None
        if any(isinstance(b, (BreakBlock, ContinueBlock, ReturnBlock)) for b in loop.all_control_flow_blocks()):
            return None
        located = [(region, edge) for region in loop.all_control_flow_regions() for edge in region.edges()]
        edges = [edge for region, edge in located]
        recurrent = [
            (region, edge, name, rhs)
            for region, edge in located
            for name, rhs in edge.data.assignments.items()
            if name in names_in(rhs)
        ]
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
        """The match of one counter bumped at several sites, each ``c = c + s_k`` with ``s_k >= 0`` proven.

        Every access through the counter must lie in its iteration's segment ``(c, c + inc]``: the steps of the bumps
        that precede it on its path bound it from below, its own index from above (:meth:`several_segments_are_own`).
        """
        if not loop.loop_variable or loop.inverted or get_loop_stride(loop) != 1:
            return None
        if get_init_assignment(loop) is None or get_loop_end(loop) is None:
            return None
        if any(isinstance(b, (BreakBlock, ContinueBlock, ReturnBlock)) for b in loop.all_control_flow_blocks()):
            return None
        located = [(region, edge) for region in loop.all_control_flow_regions() for edge in region.edges()]
        edges = [edge for region, edge in located]
        recurrent = [
            (region, edge, name, rhs)
            for region, edge in located
            for name, rhs in edge.data.assignments.items()
            if name in names_in(rhs)
        ]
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
        """``(region, edge, step)`` per bump ``c = c + s`` of an unconditional edge, or ``None`` unless every ``s`` is
        a plain expression free of the counter and proven ``>= 0`` (else a later segment could move back over an
        earlier one)."""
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

    def several_segments_are_own(
        self, sdfg: SDFG, loop: LoopRegion, bumps: list, counter: str, arrays: frozenset[str]
    ) -> bool:
        """Whether every access to ``arrays`` lies in ``(c_in, c_in + inc]``: at ``c + d`` after bumps of steps
        ``P`` that surely ran, with ``d <= 0`` (at most what the iteration has bumped) and ``P + d >= 1``. With every
        step ``>= 0`` the segments of consecutive iterations are then disjoint."""
        facts = sdfg.facts()
        # Every state that touches a counter-indexed array must keep its accesses inside the iteration's segment
        for state in loop.states():
            accesses = [n for n in state.data_nodes() if n.data in arrays]
            if not accesses:
                continue
            ran = self.preceding_steps(state, loop, bumps)
            if ran is None or any(state.entry_node(node) is not None for node in accesses):
                return False
            # Each access node is checked on its read and write subsets
            for node in accesses:
                sides = [e.data.get_dst_subset(e, state) for e in state.in_edges(node) if not e.data.is_empty()]
                sides += [e.data.get_src_subset(e, state) for e in state.out_edges(node) if not e.data.is_empty()]
                # Some dimension of each subset must sit inside the segment the bumps so far opened
                for subset in sides:
                    if not isinstance(subset, subsets.Range) or not any(
                        self.index_after_bumps(begin, end, counter, ran, facts) for begin, end, stride in subset.ranges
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
        """Whether a constant bump in ``region`` runs a number of times per iteration of ``loop`` that the
        induction-variable substitution closes: no guard between, and inner loops whose bounds the iteration does not
        change (a rectangular nest)."""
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
        """The containers the body writes that a test, a loop bound or an assignment reads (QE's ``nh(j)`` copied into
        a scalar for the inner bound), with those their writers read. ``None`` when a writer reads the counter, writes
        a global or does more than tasklets and copies: phase 1 keeps only these writers."""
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
        """Whether every access to ``arrays`` in ``loop`` lies in its iteration's segment ``[c, c + s)``: under the
        region holding the bump, before or after it, through the counter in one dimension whose bounds, over the
        ranges of the loops between, stay in the segment."""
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
            for node in accesses:
                if state.entry_node(node) is not None:
                    return False
                edges = [(e, e.data.get_dst_subset(e, state)) for e in state.in_edges(node)]
                edges += [(e, e.data.get_src_subset(e, state)) for e in state.out_edges(node)]
                for edge, subset in edges:
                    if edge.data.is_empty():
                        continue
                    if not isinstance(subset, subsets.Range) or not any(
                        self.dimension_in_segment(begin, end, c, s, offset, inner, facts)
                        for begin, end, stride in subset.ranges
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
        """Give ``loop`` its own copy of the transient ``name`` when no value crosses the loop's boundary: every access
        outside it overwrites all of ``name`` unread (:meth:`ScalarFission.overwritten_unread`), no interstate edge
        reads it, and each iteration writes what it reads (:meth:`BufferExpansion.defined_before_read`). The copy is
        then confined to ``loop``, so the buffer expansion of phase 3 may take it. Whether it split."""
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
            if cur.pinned_sequential:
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
