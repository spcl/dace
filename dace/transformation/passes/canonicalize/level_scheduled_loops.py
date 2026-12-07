# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Lift the row loop of a level-scheduled sweep (sparse triangular solve) when a valid level schedule is declared or
checked once at entry.

The sweep walks levels ``l`` in order and, inside one level, the rows ``i = Q[t]`` for ``t`` in ``[P[l], P[l + 1])``.
Each row writes ``W[i]`` and reads ``W[J[k]]`` for ``k`` in ``[R[i], R[i + 1])``. When every nonzero ``(i, j)``,
``j != i``, of the CSR pattern ``(R, J)`` has ``level(j) < level(i)`` and no row sits in two places of ``Q``, the rows
of one level are independent: the level loop stays sequential and the row loop is a doall without atomics.
"""

from collections import Counter
from typing import Any, NamedTuple

import sympy

from dace import SDFG, InterstateEdge, Memlet, dtypes, symbolic
from dace.config import Config
from dace.ordered import OrderedSet
from dace.sdfg import nodes
from dace.sdfg import tasklet_utils as tutil
from dace.sdfg.state import (
    ConditionalBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    SDFGState,
    SymbolResolver,
)
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.analysis import array_facts, loop_analysis

#: What a lifted row loop is, for a CPF reader: the premise and where it comes from.
LEVEL_HINT = (
    "parallel -- level-scheduled: the rows {order}[{var}] of one level of {levels} depend only on rows of earlier "
    "levels in the CSR pattern ({indptr}, {indices}), so {target} is written once per row and read only at rows "
    "already final; {provenance}"
)


class Schedule(NamedTuple):
    """The arrays of one level-scheduled row loop."""

    levels: str  # P: level l holds the rows order[levels[l] .. levels[l + 1]]
    order: str  # Q: the rows, level by level
    indptr: str  # R: the CSR row pointers of the dependence pattern
    indices: str  # J: its column indices
    target: str  # W: written at the row, read at the row's columns


def subscript(expr: Any) -> tuple[str, Any] | None:
    """``(A, index)`` when ``expr`` is the one-dimensional load ``A[index]``."""
    if isinstance(expr, symbolic.Subscript) and len(expr.args) == 2:
        return str(expr.args[0]), expr.args[1]
    return None


def same(first: Any, second: Any) -> bool:
    return str(symbolic.simplify(first)) == str(symbolic.simplify(second))


def resolve(expr: Any, layers: list[dict[str, Any]]) -> Any | None:
    """``expr`` with the bindings of each layer, innermost first, substituted to a fixpoint."""
    for bindings in layers:
        expr = array_facts.bound_expression(expr, bindings, Counter(dict.fromkeys(bindings, 1)))
        if expr is None:
            return None
    return expr


class LevelLoop:
    """The analysis of one candidate row loop; :meth:`prove` returns the :class:`Schedule` or ``None``."""

    def __init__(self, loop: LoopRegion):
        self.loop = loop
        self.var = loop.loop_variable
        self.bindings, assigned = array_facts.loop_bindings(loop)
        # A name assigned twice has no one value: leave it out, so expressions naming it do not resolve
        self.bindings = {k: v for k, v in self.bindings.items() if assigned[k] == 1}

    def segment(self) -> tuple[str, str] | None:
        """``(P, Q)`` when the loop runs over ``[P[e], P[e + 1])`` with unit step and binds a row ``Q[var]``."""
        bounds = array_facts.resolved_range(self.loop)
        if bounds is None or bounds[2] != 1:
            return None
        low, high = subscript(bounds[0]), subscript(bounds[1] + 1)
        if low is None or high is None or low[0] != high[0] or not same(high[1], low[1] + 1):
            return None
        if self.var in {str(s) for s in low[1].free_symbols}:
            return None
        orders = [
            loaded[0]
            for value in self.bindings.values()
            if (loaded := subscript(value)) is not None and same(loaded[1], symbolic.symbol(self.var))
        ]
        return (low[0], orders[0]) if len(orders) == 1 else None

    def iterators(self, state: SDFGState, entry: nodes.MapEntry | None) -> dict[str, tuple[Any, Any]]:
        """Every inner loop's and the map's iterator around an access, with its inclusive range in the loop's names."""
        found: dict[str, tuple[Any, Any]] = {}
        region = state.parent_graph
        while region is not None and region is not self.loop:
            if isinstance(region, LoopRegion) and loop_analysis.get_loop_stride(region) == 1:
                start, end = loop_analysis.get_init_assignment(region), loop_analysis.get_loop_end(region)
                if start is not None and end is not None:
                    found[region.loop_variable] = (start, end)
            region = region.parent_graph
        if entry is not None:
            for param, (begin, end, step) in zip(entry.map.params, entry.map.range):
                if step == 1:
                    found[param] = (begin, end)
        return found

    def classify(self, index: Any, iterators: dict[str, tuple[Any, Any]], order: str) -> tuple[str, str] | str | None:
        """``"own"`` for ``Q[var]``, ``(R, J)`` for ``J[k]`` with ``k`` over ``[R[Q[var]], R[Q[var] + 1])``, else
        ``None``."""
        row = symbolic.pystr_to_symbolic(f"{order}[{self.var}]")
        if same(index, row):
            return "own"
        loaded = subscript(index)
        if loaded is None or not isinstance(loaded[1], sympy.Symbol) or str(loaded[1]) not in iterators:
            return None
        begin, end = (resolve(b, [self.bindings]) for b in iterators[str(loaded[1])])
        first, last = subscript(begin), subscript(None if end is None else end + 1)
        if first is None or last is None or first[0] != last[0]:
            return None
        if not same(first[1], row) or not same(last[1], row + 1):
            return None
        return (first[0], loaded[0])

    def accesses(self, target: str, order: str) -> OrderedSet | None:
        """The CSR patterns ``(R, J)`` the reads of ``target`` follow, when every write of it in the loop is at its
        row and every read at its row or at one of the row's columns; ``None`` otherwise."""
        arrays = self.loop.sdfg.arrays
        if any(m.data == target for e in self.loop.all_interstate_edges() for m in e.data.get_read_memlets(arrays)):
            return None
        patterns: OrderedSet = OrderedSet()
        states = [b for b in self.loop.all_control_flow_blocks() if isinstance(b, SDFGState)]
        for block in [self.loop, *self.loop.all_control_flow_blocks()]:
            if not isinstance(block, SDFGState) and any(m.data == target for m in block.get_meta_read_memlets()):
                return None
        for state in states:
            for node in state.data_nodes():
                if node.data != target:
                    continue
                for edge in state.in_edges(node):
                    if edge.data.is_empty():
                        continue
                    subset = edge.data.get_dst_subset(edge, state)
                    if isinstance(edge.src, (nodes.MapExit, nodes.NestedSDFG)) or subset is None or len(subset) != 1:
                        return None
                    index = resolve(subset[0][0], [self.bindings])
                    if subset.num_elements() != 1 or index is None or self.classify(index, {}, order) != "own":
                        return None
                for edge in state.out_edges(node):
                    if edge.data.is_empty():
                        continue
                    found = self.reads(state, edge, order)
                    if found is None:
                        return None
                    patterns |= found
        return patterns

    def reads(self, state: SDFGState, edge: Any, order: str) -> OrderedSet | None:
        """The patterns of the reads behind ``edge``: a direct read, or one map scope over one nested SDFG."""
        if not isinstance(edge.dst, (nodes.MapEntry, nodes.NestedSDFG)):
            return self.read_at(edge.data.get_src_subset(edge, state), self.iterators(state, None), [], order)
        if not isinstance(edge.dst, nodes.MapEntry) or not edge.dst_conn or not edge.dst_conn.startswith("IN_"):
            return None
        entry = edge.dst
        found: OrderedSet = OrderedSet()
        for inner in state.out_edges_by_connector(entry, "OUT_" + edge.dst_conn[len("IN_") :]):
            nested = inner.dst
            # Indices inside are absolute only when the nested SDFG receives the whole array
            whole = array_facts.covers_whole(inner.data.subset, state.sdfg.arrays[edge.data.data])
            if not isinstance(nested, nodes.NestedSDFG) or inner.data.is_empty() or not whole:
                return None
            layers = [
                nested_symbol_bindings(state, nested),
                {
                    name: symbolic.pystr_to_symbolic(str(value))
                    for name, value in nested.symbol_mapping.items()
                    if str(value) != name
                },
            ]
            iterators = self.iterators(state, entry)
            for block in nested.sdfg.all_control_flow_blocks():
                if not isinstance(block, SDFGState):
                    if any(m.data == inner.dst_conn for m in block.get_meta_read_memlets()):
                        return None
                    continue
                for node in block.data_nodes():
                    if node.data != inner.dst_conn:
                        continue
                    if any(not e.data.is_empty() for e in block.in_edges(node)):
                        return None
                    for read in block.out_edges(node):
                        if read.data.is_empty():
                            continue
                        if isinstance(read.dst, (nodes.MapEntry, nodes.NestedSDFG)):
                            return None
                        patterns = self.read_at(read.data.get_src_subset(read, block), iterators, layers, order)
                        if patterns is None:
                            return None
                        found |= patterns
        return found

    def read_at(
        self, subset: Any, iterators: dict[str, tuple[Any, Any]], layers: list[dict[str, Any]], order: str
    ) -> OrderedSet | None:
        if subset is None or len(subset) != 1 or subset.num_elements() != 1:
            return None
        index = resolve(subset[0][0], [*layers, self.bindings])
        kind = None if index is None else self.classify(index, iterators, order)
        if kind is None:
            return None
        return OrderedSet() if kind == "own" else OrderedSet([kind])

    def prove(self, target: str) -> Schedule | None:
        found = self.segment()
        if found is None:
            return None
        levels, order = found
        patterns = self.accesses(target, order)
        if patterns is None or len(patterns) != 1:
            return None
        indptr, indices = next(iter(patterns))
        named = (levels, order, indptr, indices)
        sdfg = self.loop.sdfg
        if target in named or any(n not in sdfg.arrays or len(sdfg.arrays[n].shape) != 1 for n in named):
            return None
        return Schedule(levels, order, indptr, indices, target)


def nested_symbol_bindings(state: SDFGState, nested: nodes.NestedSDFG) -> dict[str, Any]:
    from dace.transformation.interstate.loop_to_map import nested_bindings  # avoid an import loop

    return nested_bindings(state, nested)


def declared(loop: LoopRegion, schedule: Schedule) -> bool:
    """Whether the program declares ``schedule`` a valid level schedule: ``order`` cut at ``levels`` and ``indices``
    rowed by ``indptr`` each carry a ``LEVEL_SCHEDULE`` fact, and those are the program's only two, so they belong
    together."""
    resolver = SymbolResolver()
    kind = symbolic.DataFactKind.LEVEL_SCHEDULE
    order = [f.segments for f in resolver.data_facts_at(loop, schedule.order) if f.kind is kind]
    indices = [f.segments for f in resolver.data_facts_at(loop, schedule.indices) if f.kind is kind]
    sdfg = loop.sdfg
    every = [f for name in sdfg.arrays for f in sdfg.data_assumptions(name) if f.kind is kind]
    return order == [schedule.levels] and indices == [schedule.indptr] and len(every) == 2


def anchor_of(loop: LoopRegion, schedule: Schedule) -> ControlFlowBlock:
    """The outermost block around ``loop`` in its SDFG that writes none of the schedule's arrays: the guard runs once,
    before it."""
    names = (schedule.levels, schedule.order, schedule.indptr, schedule.indices)
    anchor: ControlFlowBlock = loop
    region = loop.parent_graph
    while isinstance(region, LoopRegion) and not any(array_facts.writes(region, n) for n in names):
        anchor, region = region, region.parent_graph
    return anchor


def add_level_guard(sdfg: SDFG, anchor: ControlFlowBlock, schedule: Schedule) -> None:
    """Splice before ``anchor`` the O(nnz) check that traps unless ``schedule`` is valid: ``order`` names no row
    twice, and every nonzero ``(i, j)``, ``j != i``, of a scheduled row ``i`` has ``level(j) < level(i)``."""
    levels, order, indptr, indices = schedule.levels, schedule.order, schedule.indptr, schedule.indices
    rows = symbolic.simplify(sdfg.arrays[indptr].shape[0] - 1)
    count = symbolic.simplify(sdfg.arrays[levels].shape[0] - 1)
    level = sdfg.add_transient(sdfg.temp_data_name(), (rows,), dtypes.int64, find_new_name=True)[0]
    taken: OrderedSet = OrderedSet()

    def fresh(base: str) -> str:
        name, index = sdfg.find_new_symbol(base), 0
        while name in taken:
            name, index = sdfg.find_new_symbol(f"{base}_{index}"), index + 1
        taken.add(name)
        return name

    def counted(parent: ControlFlowRegion, label: str, var: str, first: str, end: str) -> LoopRegion:
        loop = LoopRegion(label, f"{var} < {end}", var, f"{var} = {first}", f"{var} = {var} + 1")
        parent.add_node(loop, is_start_block=parent.number_of_nodes() == 0)
        return loop

    def store(state: SDFGState, label: str, value: str, element: str) -> None:
        tasklet = state.add_tasklet(label, {}, {"__out": None}, f"__out = {value}")
        state.add_edge(tasklet, "__out", state.add_write(level), None, Memlet(f"{level}[{element}]"))

    def check(state: SDFGState, label: str, condition: str, reads: dict[str, str]) -> None:
        guard = tutil.add_abort_guard(state, label, condition, dict.fromkeys(reads))
        for connector, element in reads.items():
            state.add_edge(state.add_read(level), None, guard, connector, Memlet(f"{level}[{element}]"))

    def bound_loop(parent: ControlFlowRegion, label: str, var: str, pointer: str, segment: str) -> LoopRegion:
        """``for var in [pointer[segment], pointer[segment + 1])``, its bounds bound on the edge before it."""
        first, last = fresh("__lvl_first"), fresh("__lvl_last")
        bind = parent.add_state(f"{label}_bind", is_start_block=True)
        loop = LoopRegion(label, f"{var} < {last}", var, f"{var} = {first}", f"{var} = {var} + 1")
        parent.add_node(loop)
        assignments = {first: f"{pointer}[{segment}]", last: f"{pointer}[{segment} + 1]"}
        parent.add_edge(bind, loop, InterstateEdge(assignments=assignments))
        return loop

    guard = ControlFlowRegion("level_schedule_check", sdfg=sdfg)
    # Every row starts in no level
    i = fresh("__lvl_i")
    clear = counted(guard, "lvl_check_clear", i, "0", str(rows))
    store(clear.add_state("clear", is_start_block=True), "lvl_clear", "-1", i)
    # Each scheduled row gets its level, once
    lv, t, row = fresh("__lvl_l"), fresh("__lvl_t"), fresh("__lvl_row")
    assign = counted(guard, "lvl_check_assign", lv, "0", str(count))
    members = bound_loop(assign, "lvl_check_members", t, levels, lv)
    bind = members.add_state("bind", is_start_block=True)
    once = members.add_state("once")
    members.add_edge(bind, once, InterstateEdge(assignments={row: f"{order}[{t}]"}))
    check(once, "check_level_once", "__seen >= 0", {"__seen": row})
    mark = members.add_state("mark")
    members.add_edge(once, mark, InterstateEdge())
    store(mark, "lvl_mark", lv, row)
    # Every dependence of a scheduled row lies in an earlier level
    r, k, col = fresh("__lvl_r"), fresh("__lvl_k"), fresh("__lvl_col")
    depend = counted(guard, "lvl_check_depend", r, "0", str(rows))
    nonzeros = bound_loop(depend, "lvl_check_nonzeros", k, indptr, r)
    bind = nonzeros.add_state("bind", is_start_block=True)
    earlier = nonzeros.add_state("earlier")
    nonzeros.add_edge(bind, earlier, InterstateEdge(assignments={col: f"{indices}[{k}]"}))
    check(
        earlier,
        "check_level_earlier",
        f"{col} != {r} and __own >= 0 and __dep >= __own",
        {"__own": r, "__dep": col},
    )
    previous = None
    for block in (clear, assign, depend):
        if previous is not None:
            guard.add_edge(previous, block, InterstateEdge())
        previous = block

    parent = anchor.parent_graph
    was_start = parent.start_block is anchor
    incoming = list(parent.in_edges(anchor))
    parent.add_node(guard, is_start_block=was_start)
    for edge in incoming:
        parent.add_edge(edge.src, guard, edge.data)
        parent.remove_edge(edge)
    parent.add_edge(guard, anchor, InterstateEdge())


def skip_when_empty(loop: LoopRegion) -> None:
    """Run ``loop`` only when its range is not empty: most levels of a schedule sized for one row a level are empty,
    and the doall of each would still cost its barrier (82654 barriers on a 971-level matrix)."""
    start, end = loop_analysis.get_init_assignment(loop), loop_analysis.get_loop_end(loop)
    parent = loop.parent_graph
    branch = ConditionalBlock(f"{loop.label}_nonempty", sdfg=loop.sdfg, parent=parent)
    body = ControlFlowRegion(f"{loop.label}_nonempty_body", sdfg=loop.sdfg)
    branch.add_branch(f"({start}) <= ({end})", body)
    was_start = parent.start_block is loop
    incoming, outgoing = list(parent.in_edges(loop)), list(parent.out_edges(loop))
    parent.add_node(branch, is_start_block=was_start)
    for edge in incoming:
        parent.add_edge(edge.src, branch, edge.data)
    for edge in outgoing:
        parent.add_edge(branch, edge.dst, edge.data)
    parent.remove_node(loop)
    body.add_node(loop, is_start_block=True)


class LevelScheduledLoops(ppl.Pass):
    """Lift every row loop :class:`LevelLoop` proves level-scheduled: on the declared ``LEVEL_SCHEDULE`` facts, else
    behind the entry guard that checks the schedule (config ``guards``)."""

    CATEGORY: str = "Parallelization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.Nodes | ppl.Modifies.Symbols | ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: how many loops were lifted, or ``None`` if none were."""
        from dace.transformation.interstate.loop_to_map import LoopToMap
        from dace.transformation.passes.parallelization.parallelize_loops import ParallelizeLoops

        guards = Config.get_bool("optimizer", "canonicalization", "guards")
        lifted = 0
        for region in list(sdfg.all_control_flow_regions()):
            if not isinstance(region, LoopRegion) or region.sdfg is not sdfg or LevelLoop(region).segment() is None:
                continue
            probe = LoopToMap()
            if ParallelizeLoops().accepts(region, probe) or probe.last_refusal is None:
                continue
            target = probe.last_refusal.container
            schedule = None if not target else LevelLoop(region).prove(target)
            if schedule is None:
                continue
            probe = LoopToMap()
            probe.contract_arrays = probe.contract_reads = frozenset({target})
            if not ParallelizeLoops().accepts(region, probe):
                continue
            provenance = "declared"
            if not declared(region, schedule):
                if not guards:
                    continue
                add_level_guard(sdfg, anchor_of(region, schedule), schedule)
                provenance = "the check before the loop traps unless the schedule is valid"
            skip_when_empty(region)
            var = region.loop_variable
            before = OrderedSet(id(n) for n, parent in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry))
            if ParallelizeLoops(propagate=False).parallelize_loop(sdfg, region, proven=True):
                hint = LEVEL_HINT.format(var=var, provenance=provenance, **schedule._asdict())
                for node, parent in sdfg.all_nodes_recursive():
                    if isinstance(node, nodes.MapEntry) and id(node) not in before and var in node.map.params:
                        node.specialization_hint = "\n".join(h for h in (hint, node.specialization_hint) if h)
                lifted += 1
        return lifted or None
