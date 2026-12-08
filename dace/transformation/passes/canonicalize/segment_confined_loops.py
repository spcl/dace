# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Lift a loop over the segments of a pointer array when every iteration touches only its own segment."""

import ast
import copy
from typing import Any, NamedTuple

import sympy

from dace import SDFG, InterstateEdge, Memlet, dtypes, symbolic
from dace.ordered import OrderedSet
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, SDFGState
from dace.sdfg.tasklet_utils import tasklet_assignment
from dace.sdfg.utils import innermost_loop
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.analysis import array_facts, loop_analysis
from dace.transformation.passes.loop_specialization import label_arm, specialize_loop_under_condition
from dace.transformation.passes.parallelization.parallelize_loops import parallelize_loop

#: What a lifted segment loop is, for a CPF reader: what the proof covers (accesses to the arrays the loop writes; reads
#: of the others are free) and the data facts the checks before the loop find before this arm runs.
SEGMENT_HINT = (
    "parallel -- segment-confined: iteration {var} accesses the arrays the loop writes only at [{var}] or inside "
    "[{pointer}[{var}], {pointer}[{var} + 1]), and the checks before the loop found {checked}"
)

#: The in-order arm: what failed, and why the order then matters.
SEGMENT_FALLBACK = (
    "sequential -- a check before the loop found one of {checked} violated: iterations may touch each other's "
    "segments, so this arm keeps the order"
)


def checked_facts(var: str, proof: "Proof", declared: frozenset[str] = frozenset()) -> str:
    """Every data fact the entry checks of ``proof`` test; the ``declared`` pointers' order is assumed, not checked."""
    checked = [
        f"{pointer} is nondecreasing" + (" (declared)" if pointer in declared else "")
        for pointer in sorted(OrderedSet([proof.pointer, *proof.secondary]))
    ]
    checked += [
        f"{array}[{rows}[{var}] .. {rows}[{var} + 1]] lies inside the segment"
        for array, rows in sorted(proof.index_facts)
    ]
    checked += [
        f"the {array} entries of each member's {rows} row lie inside the segment"
        for array, rows in sorted(proof.csr_facts)
    ]
    return ", ".join(checked)


def segment_hint(var: str, proof: "Proof", declared: frozenset[str] = frozenset()) -> str:
    """:data:`SEGMENT_HINT` for ``proof``."""
    return SEGMENT_HINT.format(var=var, pointer=proof.pointer, checked=checked_facts(var, proof, declared))


def load(text: str) -> tuple[str, str] | None:
    """``(array, index)`` of an assignment value that is one subscript load ``A[index]``, else ``None``."""
    try:
        expr = ast.parse(text.strip(), mode="eval").body
    except SyntaxError:
        return None
    if isinstance(expr, ast.Subscript) and isinstance(expr.value, ast.Name) and not isinstance(expr.slice, ast.Tuple):
        return expr.value.id, ast.unparse(expr.slice)
    return None


def without(expr, name: str) -> str | None:
    """``expr - name`` as text, subtracting the symbol object ``expr`` itself holds (a fresh symbol of the same
    name may carry other assumptions and not cancel); ``None`` when ``name`` does not occur in ``expr``."""
    symbol = next((s for s in expr.free_symbols if str(s) == name), None)
    return None if symbol is None else str(symbolic.simplify(expr - symbol))


def offset_from(index: str, var: str) -> int | None:
    """``k`` when ``index`` is ``var + k`` for an integer constant ``k``, else ``None`` -- also for a
    comparison or other boolean value (``max_b <= knob``), which has no difference to take."""
    try:
        diff = symbolic.simplify(symbolic.pystr_to_symbolic(index) - symbolic.pystr_to_symbolic(var))
        return int(diff)
    except (TypeError, ValueError):
        return None


class WorklistWrite(NamedTuple):
    """A write ``array[base + n]`` (or ``array[base + j]``, ``j < n``) with ``n`` the bounding counter."""

    state: SDFGState
    edge: Any
    array: str
    counter: str
    index: Any


def edge_accesses(state: SDFGState, edge: Any) -> list[tuple[str, Any]]:
    """``(container, subset)`` of each access ``edge`` makes: both sides of a copy, each at its own subset."""
    if edge.data.is_empty():
        return []
    if isinstance(edge.src, nodes.AccessNode) and isinstance(edge.dst, nodes.AccessNode):
        return [
            (edge.src.data, edge.data.get_src_subset(edge, state)),
            (edge.dst.data, edge.data.get_dst_subset(edge, state)),
        ]
    return [(edge.data.data, edge.data.subset)]


class Range(NamedTuple):
    """An inner loop's iteration range, classified."""

    kind: str  # "segment", "row", "worklist", or "other"
    source: str  # the pointer array (segment / row), or the bounding counter (worklist)
    member: str | None  # the member a row range belongs to


class Proof(NamedTuple):
    """What the entry guard checks for a confined loop."""

    pointer: str  # the component pointer array: iteration c owns pointer[c] .. pointer[c + 1]
    secondary: set[str]  # further pointer arrays whose segments index arrays are read over
    index_facts: set[tuple[str, str]]  # (A, Q): A[Q[c] : Q[c + 1]] lies in the component
    csr_facts: set[tuple[str, str]]  # (A, R): A[R[s] : R[s + 1]] lies in the component for every member s


class SegmentLoop:
    """The analysis of one candidate loop; :meth:`prove` returns the :class:`Proof` or ``None``."""

    def __init__(self, sdfg: SDFG, loop: LoopRegion):
        self.sdfg = sdfg
        self.loop = loop
        self.var = loop.loop_variable
        self.assignments: dict[str, list[str]] = {}
        self.assigned_in: dict[str, list[ControlFlowRegion]] = {}
        for edge in loop.all_interstate_edges():
            for name, value in edge.data.assignments.items():
                self.assignments.setdefault(name, []).append(value)
                self.assigned_in.setdefault(name, []).append(edge.src.parent_graph)

    def resolve(self, expr, region: ControlFlowRegion):
        """``expr`` with every symbol bound once, in ``region`` itself, to an expression without loads replaced by
        that expression: canonical form names a write's index (``slice = base + n``) or a loop's bound
        (``n_match = n_front``) on the edge just before it."""
        for symbol in list(expr.free_symbols):
            name = str(symbol)
            values = self.assignments.get(name, [])
            if len(values) != 1 or self.assigned_in[name][0] is not region or load(values[0]) is not None:
                continue
            if "[" in values[0]:
                continue
            expr = expr.subs(symbol, symbolic.pystr_to_symbolic(values[0]))
        return symbolic.simplify(expr)

    # --- symbols --------------------------------------------------------------------------------------------

    def pointer_binding(self, symbol: str) -> tuple[str, int] | None:
        """``(P, k)`` when ``symbol`` is bound once, to ``P[var + k]``."""
        values = self.assignments.get(symbol, [])
        if len(values) != 1 or (loaded := load(values[0])) is None:
            return None
        offset = offset_from(loaded[1], self.var)
        return (loaded[0], offset) if offset in (0, 1) else None

    def counters(self) -> set[str]:
        """Symbols every assignment of which is ``0`` or ``itself + 1``."""
        found = set()
        for name, values in self.assignments.items():
            if all(v.strip() in ("0", "(0)") or offset_from(v, name) == 1 for v in values) and any(
                offset_from(v, name) == 1 for v in values
            ):
                found.add(name)
        return found

    def ranges(self, members: set[str], counters: set[str]) -> dict[str, Range]:
        """Every inner loop's variable, with its range classified."""
        classified = {}
        for region in self.loop.all_control_flow_regions():
            if region is self.loop or not isinstance(region, LoopRegion):
                continue
            start = loop_analysis.get_init_assignment(region)
            end = loop_analysis.get_loop_end(region)
            stride = loop_analysis.get_loop_stride(region)
            kind = Range("other", "", None)
            if start is not None and end is not None and stride == 1:
                low = str(start)
                count = self.resolve(symbolic.simplify(end + 1), region.parent_graph)
                # A loop from 0 is empty either way: the closed form of a counter guards its own zero-trip case
                if low == "0" and isinstance(count, sympy.Max) and 0 in count.args:
                    count = sympy.Max(*(arg for arg in count.args if arg != 0))
                high = str(count)
                low_ptr, high_ptr = self.pointer_binding(low), self.pointer_binding(high)
                if low_ptr and high_ptr and low_ptr[0] == high_ptr[0] and (low_ptr[1], high_ptr[1]) == (0, 1):
                    kind = Range("segment", low_ptr[0], None)
                elif low == "0" and high in counters:
                    kind = Range("worklist", high, None)
                else:
                    row = self.row_range(low, high, members)
                    if row is not None:
                        kind = Range("row", *row)
            classified[region.loop_variable] = kind
        return classified

    def row_range(self, low: str, high: str, members: set[str]) -> tuple[str, str] | None:
        """``(R, m)`` when ``low`` is bound to ``R[m]`` and ``high`` to ``R[m + 1]`` for a member ``m``."""
        lows, highs = self.assignments.get(low, []), self.assignments.get(high, [])
        if len(lows) != 1 or len(highs) != 1:
            return None
        lo, hi = load(lows[0]), load(highs[0])
        if lo is None or hi is None or lo[0] != hi[0] or lo[1] not in members:
            return None
        return (lo[0], lo[1]) if offset_from(hi[1], lo[1]) == 1 else None

    # --- containers -----------------------------------------------------------------------------------------

    def states(self) -> list[SDFGState]:
        return [b for b in self.loop.all_control_flow_blocks() if isinstance(b, SDFGState)]

    def written(self) -> set[str]:
        return {node.data for state in self.states() for node in state.data_nodes() if state.in_degree(node) > 0}

    def worklist_writes(self, counters: set[str], ranges: dict[str, "Range"]) -> list[WorklistWrite]:
        """``(state, edge, array, counter)`` of every write ``W[base + n]`` for a counter ``n``, or ``W[base + j]``
        for ``j`` a loop variable running below the counter ``n``."""
        found = []
        for state in self.states():
            for edge in state.edges():
                if not isinstance(edge.dst, nodes.AccessNode) or edge.data.is_empty():
                    continue
                written = edge.data.get_dst_subset(edge, state)
                if written is None or len(written) != 1 or written.num_elements() != 1:
                    continue
                index = self.resolve(written[0][0], state.parent_graph)
                for symbol in map(str, index.free_symbols):
                    binding = self.pointer_binding(symbol)
                    if not binding or binding[1] != 0:
                        continue
                    rest = without(index, symbol)
                    if rest in counters:
                        found.append(WorklistWrite(state, edge, edge.dst.data, rest, index))
                    elif rest in ranges and ranges[rest].kind == "worklist":
                        found.append(WorklistWrite(state, edge, edge.dst.data, ranges[rest].source, index))
        return found

    # --- the proof ------------------------------------------------------------------------------------------

    def prove(self) -> Proof | None:
        if loop_analysis.get_init_assignment(self.loop) != 0 or loop_analysis.get_loop_stride(self.loop) != 1:
            return None
        if any(isinstance(n, nodes.NestedSDFG) for state in self.states() for n in state.nodes()):
            return None
        counters = self.counters()
        worklist_writes = self.worklist_writes(counters, self.ranges(set(), counters))
        pointer = self.worklist_pointer(worklist_writes)
        if pointer is None:
            return None
        worklists = {write.array for write in worklist_writes}
        base_symbols = {s for s in self.assignments if self.pointer_binding(s) == (pointer, 0)}
        members, index_facts, csr_facts = self.member_symbols(counters, worklists, base_symbols)
        ranges = self.ranges(members, counters)

        if not self.accesses_confined(members, counters, worklists, base_symbols, ranges):
            return None
        if not self.worklists_store_members(worklist_writes, members):
            return None
        bounded = self.bounded_counters(counters, ranges, members)
        if any(write.counter not in bounded for write in worklist_writes):
            return None
        secondary = {fact[1] for fact in index_facts}
        return Proof(pointer, secondary, index_facts, csr_facts)

    def worklist_pointer(self, worklist_writes) -> str | None:
        """The one pointer array every worklist write is indexed from, at offset 0."""
        bases = set()
        for write in worklist_writes:
            for symbol in map(str, write.index.free_symbols):
                binding = self.pointer_binding(symbol)
                if binding and binding[1] == 0:
                    bases.add(binding[0])
        return bases.pop() if len(bases) == 1 else None

    def load_fact(self, array: str, index: str, ranges, worklists, base_symbols) -> tuple[str, Any] | None:
        """How a symbol loaded from ``array[index]`` belongs to the segment: ``("index" | "csr", (array, source))``
        for a load at a segment or row position, ``("worklist", None)`` for a worklist entry, else ``None``."""
        kind = ranges.get(index)
        if kind and kind.kind == "segment":
            return "index", (array, kind.source)
        if kind and kind.kind == "row":
            return "csr", (array, kind.source)
        fact = None
        if array in worklists:
            sym = symbolic.pystr_to_symbolic(index)
            for base in base_symbols:
                rest = without(sym, base)
                if rest in ranges and ranges[rest].kind == "worklist":
                    fact = ("worklist", None)
        return fact

    def member_symbols(self, counters, worklists, base_symbols) -> tuple[set[str], set, set]:
        """The symbols loaded from the segment, as a fixed point over their loads, with the index and CSR facts."""
        members: set[str] = set()
        index_facts: set[tuple[str, str]] = set()
        csr_facts: set[tuple[str, str]] = set()
        changed = True
        while changed:
            changed = False
            ranges = self.ranges(members, counters)
            for name, values in self.assignments.items():
                if name in members or len(values) != 1 or (loaded := load(values[0])) is None:
                    continue
                fact = self.load_fact(*loaded, ranges, worklists, base_symbols)
                if fact is None:
                    continue
                if fact[0] == "index":
                    index_facts.add(fact[1])
                elif fact[0] == "csr":
                    csr_facts.add(fact[1])
                members.add(name)
                changed = True
        return members, index_facts, csr_facts

    def accesses_confined(self, members, counters, worklists, base_symbols, ranges) -> bool:
        """Whether every access to a container the loop writes is confined to the iteration's segment."""
        written = self.written()
        for state in self.states():
            for name, subset in (access for edge in state.edges() for access in edge_accesses(state, edge)):
                if name is None or name not in written:
                    continue
                desc = self.sdfg.arrays[name]
                if desc.transient and desc.total_size == 1:
                    if any(
                        n.data == name for st in self.sdfg.states() if st not in self.states() for n in st.data_nodes()
                    ):
                        return False
                    continue
                if subset is None or len(subset) != 1 or subset.num_elements() != 1:
                    return False
                index = self.resolve(subset[0][0], state.parent_graph)
                text = str(index)
                if text in members or text == self.var:
                    continue
                if name in worklists and any(
                    without(index, base) in counters
                    or ranges.get(without(index, base) or "", Range("", "", None)).kind == "worklist"
                    for base in base_symbols
                ):
                    continue
                return False
        return True

    def worklists_store_members(self, worklist_writes, members) -> bool:
        """Whether every worklist write stores a member: a tasklet ``out = x`` for a member symbol ``x``."""
        for write in worklist_writes:
            tasklet = write.edge.src
            if not isinstance(tasklet, nodes.Tasklet) or write.state.in_degree(tasklet) > 0:
                return False
            assign = tasklet_assignment(tasklet)
            if assign is None or not isinstance(assign.value, ast.Name):
                return False
            if assign.value.id not in members:
                return False
        return True

    def bounded_counters(self, counters, ranges, members) -> set[str]:
        """The counters that provably stay below the segment's width (see the module docstring)."""
        bounded = {n for n in counters if self.deduplicated(n, members)}
        changed = True
        while changed:
            changed = False
            for counter in counters - bounded:
                if self.one_per_trip(counter, ranges, bounded):
                    bounded.add(counter)
                    changed = True
        return bounded

    def increments(self, counter: str):
        return [
            edge
            for edge in self.loop.all_interstate_edges()
            if offset_from(edge.data.assignments.get(counter, "_"), counter) == 1
        ]

    def deduplicated(self, counter: str, members: set[str]) -> bool:
        """Every increment of ``counter`` sits in an arm guarded by ``flag[x] == 0`` that also sets ``flag[x]``,
        and no flag is cleared between the counter's reset and the increment."""
        flags = set()
        for edge in self.increments(counter):
            arm = edge.src.parent_graph
            block = arm.parent_graph if arm is not None else None
            if not isinstance(block, ConditionalBlock):
                return False
            condition = next((c for c, branch in block.branches if branch is arm), None)
            flag = self.cleared_flag_test(block, condition, members)
            if flag is None or not self.arm_sets(arm, flag, members):
                return False
            flags.add(flag)
        for flag in flags:
            if not self.clears_precede_resets(counter, flag):
                return False
        return True

    def cleared_flag_test(self, block: ConditionalBlock, condition, members) -> str | None:
        """The flag array ``F`` when ``condition`` is ``f == 0`` and ``f`` is loaded from ``F[x]`` for a member."""
        if condition is None:
            return None
        try:
            expr = ast.parse(condition.as_string, mode="eval").body
        except SyntaxError:
            return None
        if not (
            isinstance(expr, ast.Compare)
            and isinstance(expr.ops[0], ast.Eq)
            and isinstance(expr.left, ast.Name)
            and isinstance(expr.comparators[0], ast.Constant)
            and expr.comparators[0].value == 0
        ):
            return None
        scalar = expr.left.id
        for state in self.states():
            for node in state.data_nodes():
                if node.data != scalar:
                    continue
                for in_edge in state.in_edges(node):
                    writer = in_edge.src
                    if isinstance(writer, nodes.AccessNode):  # a copy ``F[x] -> f``
                        loaded = in_edge.data.get_src_subset(in_edge, state)
                        if loaded is not None and str(loaded[0][0]) in members:
                            return writer.data
                    for read in state.in_edges(writer) if isinstance(writer, nodes.Tasklet) else []:
                        if read.data.data and str(read.data.subset[0][0]) in members:
                            return read.data.data
        return None

    def arm_sets(self, arm: ControlFlowRegion, flag: str, members: set[str]) -> bool:
        """Whether ``arm`` writes a nonzero constant to ``flag[x]`` for a member ``x``."""
        for state in (b for b in arm.all_control_flow_blocks() if isinstance(b, SDFGState)):
            for edge in state.edges():
                if edge.data.data != flag or not isinstance(edge.dst, nodes.AccessNode):
                    continue
                if str(edge.data.subset[0][0]) not in members or not isinstance(edge.src, nodes.Tasklet):
                    continue
                value = constant_written(edge.src)
                if value is not None and value != 0:
                    return True
        return False

    def flag_clears(self, flag: str) -> list[SDFGState]:
        """The states that write zero to ``flag``."""
        return [
            state
            for state in self.states()
            for edge in state.edges()
            if edge.data.data == flag
            and isinstance(edge.dst, nodes.AccessNode)
            and isinstance(edge.src, nodes.Tasklet)
            and constant_written(edge.src) == 0
        ]

    def clears_precede_resets(self, counter: str, flag: str | None) -> bool:
        """Every increment of ``counter`` follows a reset of it, with no clear of ``flag`` (if any) in between, in the
        sequential order of the nearest region that holds both."""
        resets = [
            e
            for e in self.loop.all_interstate_edges()
            if counter in e.data.assignments and e.data.assignments[counter].strip() in ("0", "(0)")
        ]
        clears = self.flag_clears(flag) if flag is not None else []
        for increment in self.increments(counter):
            region, reset = nearest_reset(increment.src, resets)
            if region is None:
                return False
            order = sequential_order(region)
            if order is None:
                return False
            start = order[top_block(reset.dst, region)]
            here = order[top_block(increment.src, region)]
            if here < start:
                return False
            for clear in clears:
                if region_contains(region, clear):
                    position = order[top_block(clear, region)]
                    if start <= position <= here:
                        return False
        return True

    def one_per_trip(self, counter: str, ranges, bounded: set[str]) -> bool:
        """All increments of ``counter`` sit, once per trip, in one loop over ``0 .. n`` for a bounded ``n``, after a
        reset of ``counter`` in this iteration: a count carried in from an earlier iteration has no such bound."""
        increments = self.increments(counter)
        if not increments:
            return False
        loops = {innermost_loop(edge.src) for edge in increments}
        if len(loops) != 1:
            return False
        loop = loops.pop()
        if loop is None or loop is self.loop:
            return False
        kind = ranges.get(loop.loop_variable)
        if kind is None or kind.kind != "worklist" or kind.source not in bounded:
            return False
        # One increment per trip: no increment inside a loop nested in this one, and no path through two of them.
        if len(increments) != 1 or innermost_loop(increments[0].src) is not loop:
            return False
        return self.clears_precede_resets(counter, None)


def constant_written(tasklet: nodes.Tasklet) -> int | None:
    """The integer constant a one-assignment tasklet writes, else ``None``."""
    try:
        body = ast.parse(tasklet.code.as_string).body
    except SyntaxError:
        return None
    if len(body) == 1 and isinstance(body[0], ast.Assign) and isinstance(body[0].value, ast.Constant):
        value = body[0].value.value
        return int(value) if isinstance(value, (int, float, bool)) else None
    return None


def region_contains(region: ControlFlowRegion, block) -> bool:
    parent = block.parent_graph
    while parent is not None:
        if parent is region:
            return True
        parent = parent.parent_graph
    return False


def top_block(block, region: ControlFlowRegion):
    """The block of ``region``'s own graph that contains ``block``."""
    while block.parent_graph is not region:
        block = block.parent_graph
    return block


def nearest_reset(block, resets):
    """The innermost region around ``block`` that holds a reset edge in its own graph, with that edge."""
    region = block.parent_graph
    while region is not None:
        own = [e for e in resets if e in region.edges()]
        if own:
            return region, own[0]
        region = region.parent_graph
    return None, None


def sequential_order(region: ControlFlowRegion) -> dict | None:
    """The position of each block of ``region``'s graph in its one path from start to end, or ``None`` when
    its graph branches (a branch is a ``ConditionalBlock`` in canonical form, so a chain is expected)."""
    order = {}
    block = region.start_block
    while block is not None:
        if block in order:
            return None
        order[block] = len(order)
        successors = region.successors(block)
        if len(successors) > 1:
            return None
        block = successors[0] if successors else None
    return order if len(order) == region.number_of_nodes() else None


def declared_monotone(loop: LoopRegion, proof: Proof) -> frozenset[str]:
    """The pointers of ``proof`` declared nondecreasing over ``[0, n]``, ``n`` the trip count of ``loop``: the
    whole range the monotone check reads."""
    count = loop_analysis.get_loop_end(loop) + 1
    found = []
    for pointer in sorted({proof.pointer} | proof.secondary):
        for fact in array_facts.declared_facts(loop, pointer):
            if fact.kind is not symbolic.DataFactKind.NONDECREASING or fact.lo is None or fact.hi is None:
                continue
            hi, n = symbolic.equalize_symbols_across(fact.hi, count)
            if symbolic.simplify(fact.lo) == 0 and symbolic.simplify(hi - n).is_nonnegative:
                found.append(pointer)
                break
    return frozenset(found)


def add_entry_guard(sdfg: SDFG, loop: LoopRegion, proof: Proof, declared: frozenset[str] = frozenset()) -> str | None:
    """Prepend, before ``loop``, loops of checks of the data facts ``proof`` relies on, but the order of the
    ``declared`` pointers. Each check ORs a violation into one flag, bound on the edge into ``loop`` to the returned
    symbol: zero when every fact holds. ``None`` when nothing is left to check."""
    parent = loop.parent_graph
    count = str(symbolic.simplify(loop_analysis.get_loop_end(loop) + 1))
    flag, _ = sdfg.add_scalar("__seg_violation", dtypes.int64, transient=True, find_new_name=True)

    taken: set[str] = set()

    def fresh(base: str) -> str:
        # Iterators of the guard loops: bound by their loops, so reserved here rather than declared
        name, index = sdfg.find_new_symbol(base), 0
        while name in taken:
            name, index = sdfg.find_new_symbol(f"{base}_{index}"), index + 1
        taken.add(name)
        return name

    def guard_state(region: ControlFlowRegion, label: str, condition: str, reads: dict[str, str]) -> SDFGState:
        state = region.add_state(label, is_start_block=region.number_of_nodes() == 0)
        check = state.add_tasklet(
            f"check_{label}",
            {**dict.fromkeys(reads), "__seen": None},
            {"__flag": None},
            f"__flag = 1 if (__seen != 0 or ({condition})) else 0",
        )
        for connector, element in reads.items():
            array = element.split("[", 1)[0]
            state.add_edge(state.add_read(array), None, check, connector, Memlet(element))
        state.add_edge(state.add_read(flag), None, check, "__seen", Memlet(f"{flag}[0]"))
        state.add_edge(check, "__flag", state.add_write(flag), None, Memlet(f"{flag}[0]"))
        return state

    def component_loop(label: str) -> tuple[LoopRegion, str]:
        var = fresh(f"__seg_{label}")
        region = LoopRegion(f"seg_check_{label}", f"{var} < {count}", var, f"{var} = 0", f"{var} = {var} + 1")
        return region, var

    checks: list[ControlFlowRegion | SDFGState] = []
    for pointer in sorted(({proof.pointer} | proof.secondary) - declared):
        region, c = component_loop(f"monotone_{pointer}")
        guard_state(region, "monotone", "__lo > __hi", {"__lo": f"{pointer}[{c}]", "__hi": f"{pointer}[{c} + 1]"})
        checks.append(region)
    for array, secondary in sorted(proof.index_facts):
        region, c = component_loop(f"index_{array}")
        low, high, first, last = fresh("__seg_lo"), fresh("__seg_hi"), fresh("__seg_first"), fresh("__seg_last")
        entry = region.add_state("bind", is_start_block=True)
        k = fresh("__seg_k")
        inner = LoopRegion(f"seg_check_{array}_k", f"{k} < {last}", k, f"{k} = {first}", f"{k} = {k} + 1")
        region.add_node(inner)
        region.add_edge(
            entry,
            inner,
            InterstateEdge(
                assignments={
                    low: f"{proof.pointer}[{c}]",
                    high: f"{proof.pointer}[{c} + 1]",
                    first: f"{secondary}[{c}]",
                    last: f"{secondary}[{c} + 1]",
                }
            ),
        )
        guard_state(inner, "member", f"__x < {low} or __x >= {high}", {"__x": f"{array}[{k}]"})
        checks.append(region)
    for array, rows in sorted(proof.csr_facts):
        region, c = component_loop(f"csr_{array}")
        low, high = fresh("__seg_lo"), fresh("__seg_hi")
        entry = region.add_state("bind", is_start_block=True)
        s = fresh("__seg_s")
        members = LoopRegion(f"seg_check_{array}_s", f"{s} < {high}", s, f"{s} = {low}", f"{s} = {s} + 1")
        region.add_node(members)
        region.add_edge(
            entry,
            members,
            InterstateEdge(assignments={low: f"{proof.pointer}[{c}]", high: f"{proof.pointer}[{c} + 1]"}),
        )
        first, last, e = fresh("__seg_first"), fresh("__seg_last"), fresh("__seg_e")
        row_entry = members.add_state("bind_row", is_start_block=True)
        edges = LoopRegion(f"seg_check_{array}_e", f"{e} < {last}", e, f"{e} = {first}", f"{e} = {e} + 1")
        members.add_node(edges)
        members.add_edge(
            row_entry, edges, InterstateEdge(assignments={first: f"{rows}[{s}]", last: f"{rows}[{s} + 1]"})
        )
        guard_state(edges, "member", f"__x < {low} or __x >= {high}", {"__x": f"{array}[{e}]"})
        checks.append(region)

    if not checks:
        sdfg.remove_data(flag)
        return None
    # The flag starts clear; the checks follow, then the loop.
    clear = SDFGState(f"seg_check_clear_{loop.label}", sdfg=sdfg)
    reset = clear.add_tasklet("clear_violation", {}, {"__flag": None}, "__flag = 0")
    clear.add_edge(reset, "__flag", clear.add_write(flag), None, Memlet(f"{flag}[0]"))
    checks.insert(0, clear)
    predecessors = list(parent.in_edges(loop))
    # Before the first check joins ``parent``: with two source blocks the start block is ambiguous.
    was_start = parent.start_block is loop
    previous = None
    for region in checks:
        parent.add_node(region)
        if previous is None:
            for edge in predecessors:
                parent.add_edge(edge.src, region, copy.deepcopy(edge.data))
                parent.remove_edge(edge)
            if was_start:
                parent.start_block = parent.node_id(region)
        else:
            parent.add_edge(previous, region, InterstateEdge())
        previous = region
    violation = sdfg.find_new_symbol("__seg_violations")
    sdfg.add_symbol(violation, dtypes.int64)
    parent.add_edge(previous, loop, InterstateEdge(assignments={violation: flag}))
    return violation


class SegmentConfinedLoops(ppl.Pass):
    """Lift every loop :class:`SegmentLoop` proves segment-confined, behind its entry guard."""

    CATEGORY: str = "Parallelization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.Nodes | ppl.Modifies.Symbols

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: how many loops were lifted, or ``None`` if none were."""
        lifted = 0
        for region in list(sdfg.all_control_flow_regions()):
            if not isinstance(region, LoopRegion) or region.sdfg is not sdfg:
                continue
            proof = SegmentLoop(sdfg, region).prove()
            if proof is None:
                continue
            var = region.loop_variable
            declared = declared_monotone(region, proof)
            violation = add_entry_guard(sdfg, region, proof, declared)
            hint = segment_hint(var, proof, declared)
            if violation is None:
                # Every fact declared: nothing to check, the loop lifts in place
                before = OrderedSet(
                    id(node) for node, parent in sdfg.all_nodes_recursive() if isinstance(node, nodes.MapEntry)
                )
                if parallelize_loop(sdfg, region, proven=True, propagate=False):
                    # The map this lift made, and only it; a note an earlier pass left on it stays below the class.
                    for node, parent in sdfg.all_nodes_recursive():
                        if isinstance(node, nodes.MapEntry) and id(node) not in before and var in node.map.params:
                            label_arm(node, hint)
                    lifted += 1
                continue
            # A failed check runs the original loop: the parallel arm only where the checks found every fact
            done: list[bool] = []

            def parallelize(par_loop: LoopRegion, par_region: ControlFlowRegion, own: SDFG) -> None:
                done.append(parallelize_loop(own, par_loop, proven=True, propagate=False))

            fallback = SEGMENT_FALLBACK.format(checked=checked_facts(var, proof, declared))
            specialize_loop_under_condition(region, f"{violation} == 0", parallelize, sdfg, labels=(hint, fallback))
            lifted += int(any(done))
        return lifted or None
