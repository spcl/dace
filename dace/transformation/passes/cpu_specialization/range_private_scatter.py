# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The range-private lowering of a CPU :class:`~dace.libraries.standard.nodes.scatter_reduce.ScatterReduce` body.

The thread-private lowering gives each thread a copy of the whole target. Here each thread first finds the rows its
share of the map writes and counts its updates, then folds into a copy of only those rows, if they hold no more
elements than the share updates, else straight into the target with atomics::

    CPU_Persistent map (one team), nested:
        lo = rows; hi = -1; count = 0
        in a program of more than one thread, else no copy:
        CPU_Multicore map (``omp for``, static): lo = min(lo, row); hi = max(hi, row); count += 1   # no value computed
        -> private = elements of rows [lo, hi] <= count, lo_sym = lo, n_sym = hi - lo + 1 if private else 0
        Sequential map: copy[lo_sym:lo_sym + n_sym] = identity
        CPU_Multicore map (``omp for``, static):
            if private: copy[...] (op)= v        # the copy's offset keeps the row indices
            else: A[...] (op)= v                 # one atomic per write, none in a program of one thread
        a sum: the team deals out blocks of A, each thread adds the copies of all threads to its blocks, no atomics
        another op or a shifted A, Sequential map: A[lo_sym:lo_sym + n_sym] (op)= copy[...]           # one atomic per element

Both worksharing loops are ``schedule(static)`` over the same iterations, so a thread runs the same share in both.
The threads may choose differently: every write to the target inside the region is an atomic of one operator, and
nothing in the region reads it. The lowering of a sum places its own barriers behind both loops: a team it is joined to may
end its loops without one. The one behind the fold ends the atomics before the blocks are dealt out. The test is inside
the loop body, as all threads must meet the same worksharing loops.
"""

import copy
import itertools
import math
from dataclasses import dataclass
from typing import Any, NamedTuple

import sympy
from ordered_set import OrderedSet

from dace import SDFG, Memlet, data, dtypes, subsets, symbolic
from dace.frontend import operations
from dace.libraries.standard.nodes.state_scan import declare_thread_count
from dace.libraries.standard.nodes.sync import OMP_BARRIER
from dace.libraries.standard.pure_components import chain, counted_loop
from dace.libraries.tileops.nodes.tile_scatter import TileScatter
from dace.properties import CodeBlock
from dace.sdfg import InterstateEdge, nodes
from dace.sdfg.construction_utils import copy_state_contents
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, SDFGState
from dace.transformation import helpers
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow.prune_connectors import PruneConnectors
from dace.transformation.passes.analysis import scatter_privatization
from dace.transformation.passes.cpu_specialization import thread_private_scatter as tps
from dace.transformation.passes.dead_dataflow_elimination import DeadDataflowElimination
from dace.transformation.passes.loop_specialization import version_block
from dace.transformation.passes.prune_symbols import RemoveUnusedSymbols
from dace.utils import find_new_name

#: Whether the program has more than one thread.
TEAM = f"({symbolic.NUM_THREADS_SYMBOL} > 1)"
#: The type of the row bounds a thread finds.
ROW_TYPE = dtypes.int64
MIN_WCR = "lambda a, b: min(a, b)"
MAX_WCR = "lambda a, b: max(a, b)"
SUM_WCR = "lambda a, b: a + b"
#: What a thread finds of its writes to a target, in this order: the first row, the last row, the elements updated.
BOUND_WCRS = {"lo": MIN_WCR, "hi": MAX_WCR, "count": SUM_WCR}


def contiguous_rows(desc: data.Data) -> bool:
    """Whether ``desc`` is a plain C-contiguous array, so a run of its rows is one span of memory."""
    if not scatter_privatization.plain_array(desc):
        return False
    expected = 1
    for size, stride in reversed(list(zip(desc.shape, desc.strides))):
        if symbolic.equal(stride, expected) is not True:
            return False
        expected = expected * size
    return True


def range_unsupported(body: SDFG, targets: list[str]) -> str | None:
    """Why the body cannot take range-private copies of ``targets``, or ``None`` if it can."""
    state, entry = tps.find_parallel_map(body)
    exit_node = state.exit_node(entry)
    for edge in state.out_edges(exit_node):
        if edge.data.is_empty() or edge.data.data in targets:
            continue
        # The pre-pass drops the other writes of the map, so the rows must not depend on them
        if edge.data.wcr is not None or reads_in_scope(state, entry, edge.data.data):
            return f"the map also folds into or reads {edge.data.data}, which it writes"
    for name in targets:
        desc = body.arrays[name]
        if not contiguous_rows(desc):
            return f"{name} is no C-contiguous array"
        for root in state.out_edges(exit_node):
            if root.data.data != name:
                continue
            redtype = operations.detect_reduction_type(tps.fold_wcr(state, root))
            for leaf in state.memlet_tree(root).leaves():
                if isinstance(leaf.src, (nodes.Tasklet, nodes.AccessNode)):
                    continue
                if not isinstance(leaf.src, nodes.NestedSDFG):
                    return f"{leaf.src} writes {name}"
                inner_desc = leaf.src.sdfg.arrays.get(leaf.src_conn)
                if inner_desc is not None and scatter_privatization.same_layout(inner_desc, desc):
                    # The nested rows are the outer rows: the row copy takes the nested array's place
                    inner_desc = desc
                elif tps.all_rows(leaf.data, desc):
                    return f"{leaf.src} indexes {name} in another layout"
                if inner_desc is None or not scatter_privatization.nested_only_reduces(
                    leaf.src, leaf.src_conn, inner_desc, redtype
                ):
                    return f"{leaf.src} does more than fold into {name}"
    return None


def reads_in_scope(state: SDFGState, entry: nodes.MapEntry, name: str) -> bool:
    """Whether the map ``entry`` or a nested SDFG in its body reads the array ``name`` it writes."""
    if any(edge.data.data == name for edge in state.in_edges(entry)):
        return True
    for edge in state.in_edges(state.exit_node(entry)):
        if edge.data.data != name:
            continue
        for leaf in state.memlet_tree(edge).leaves():
            if isinstance(leaf.src, nodes.NestedSDFG) and leaf.src_conn in leaf.src.sdfg.read_and_write_sets()[0]:
                return True
    scope = state.scope_subgraph(entry, include_entry=False, include_exit=False)
    return any(node.data == name for node in scope.data_nodes())


@dataclass
class RowsWrite:
    """A tasklet that states the rows ``first`` to ``last`` for every write to them in its scope, which update
    ``elements`` together."""

    tasklet: nodes.Tasklet
    first: Any
    last: Any
    elements: Any

    def restate(self) -> None:
        values = zip(BOUND_WCRS, (self.first, self.last, self.elements), strict=True)
        # Python, so the symbols the rows read count as used (a C++ tasklet hides them from pruning)
        self.tasklet.code = CodeBlock("\n".join(f"__{bound} = {symbolic.symstr(value)}" for bound, value in values))


def bound_sinks(state: SDFGState, sinks: list[nodes.AccessNode], bounds: tuple[str, str, str]) -> None:
    """:func:`bound_writes` for each of ``sinks``, the access nodes of one target in ``state``."""
    stated: dict[tuple[nodes.EntryNode | None, str, str], RowsWrite] = {}
    for sink in sinks:
        bound_writes(state, sink, bounds, stated)


def bound_writes(
    state: SDFGState,
    sink: nodes.AccessNode,
    bounds: tuple[str, str, str],
    stated: dict[tuple[nodes.EntryNode | None, str, str], RowsWrite],
) -> None:
    """Replace ``sink``, an access node of a target, and the writes into it by writes of the first row, the last row and
    the number of elements each would write into the scalars ``bounds`` of the state's SDFG. What ``sink`` was ordered
    against by empty memlets is ordered against the write of the first row. A write to rows that ``stated`` holds for its
    scope only adds its elements there: the bounds of the x, y and z components of one atom are found once."""
    roots = [edge for edge in state.in_edges(sink) if not edge.data.is_empty()]
    leaves = [leaf for root in roots for leaf in state.memlet_tree(root).leaves()]
    bound_nodes = [state.add_access(name) for name in bounds]
    for leaf in leaves:
        exits = [edge.dst for edge in state.memlet_path(leaf)[:-1]]
        if isinstance(leaf.src, TileScatter):
            source, conns = scatter_bounds(state, leaf.src)
        elif isinstance(leaf.src, nodes.NestedSDFG) and tps.all_rows(leaf.data, state.sdfg.arrays[leaf.data.data]):
            source, conns = leaf.src, bound_nested(leaf.src, leaf.src_conn)
        else:
            subset = leaf.data.get_dst_subset(leaf, state)
            first, last, unused_step = subset[0]
            scope = state.entry_node(leaf.src)
            key = (scope, symbolic.symstr(first), symbolic.symstr(last))
            if key in stated:
                stated[key].elements += subset.num_elements()
                stated[key].restate()
                continue
            conns = tuple(f"__{bound}" for bound in BOUND_WCRS)
            source = state.add_tasklet(f"{bounds[0]}_rows", {}, set(conns), "")
            stated[key] = RowsWrite(source, first, last, subset.num_elements())
            stated[key].restate()
            if scope is not None:
                state.add_nedge(scope, source, Memlet())
        for conn, dst, wcr in zip(conns, bound_nodes, BOUND_WCRS.values(), strict=True):
            state.add_memlet_path(source, *exits, dst, src_conn=conn, memlet=Memlet(data=dst.data, subset="0", wcr=wcr))
            # The bounds are the thread's own: no clause, no atomic
            for edge in state.in_edges(dst):
                for path_edge in state.memlet_path(edge):
                    path_edge.data.wcr_nonatomic = True
    parents = scope_parents(state)
    before = OrderedSet(edge.src for edge in state.in_edges(sink) if edge.data.is_empty())
    after = OrderedSet(edge.dst for edge in state.out_edges(sink))
    if state.in_degree(bound_nodes[0]) > 0:
        for node in before:
            state.add_nedge(node, bound_nodes[0], Memlet())
        for node in after:
            state.add_nedge(bound_nodes[0], node, Memlet())
    else:
        state.remove_nodes_from(bound_nodes)
        for src, dst in itertools.product(before, after):
            if not state.edges_between(src, dst):
                state.add_nedge(src, dst, Memlet())
    for leaf in leaves:
        state.remove_memlet_path(leaf)
    if sink in state.nodes():
        state.remove_node(sink)
    prune(state, parents)


def scatter_bounds(state: SDFGState, scatter: TileScatter) -> tuple[nodes.Tasklet, tuple[str, ...]]:
    """The tasklet that finds the first and the last row the unmasked lanes of ``scatter`` name and the elements they
    update, and its connectors in that order."""
    lanes = range(scatter.widths[0])
    reads = {e.dst_conn: e for e in state.in_edges(scatter) if e.dst_conn in ("_idx_0", "_mask")}
    per_lane = math.prod(scatter.widths[1:])
    # (reduction of the lanes, value of a lane, value of a masked one)
    values = {
        "__lo": ("min({})", "_idx_0[{0}]", dtypes.max_value(ROW_TYPE)),
        "__hi": ("max({})", "_idx_0[{0}]", dtypes.min_value(ROW_TYPE)),
        "__count": ("{}", str(per_lane), 0),
    }
    lines = []
    for conn, (pick, lane, none) in values.items():
        if "_mask" in reads:
            lane = f"{lane} if _mask[{{0}}] else {none}"
        separator = " + " if conn == "__count" else ", "
        lines.append(f"{conn} = {pick.format(separator.join(f'({lane.format(i)})' for i in lanes))}")
    rows = state.add_tasklet(f"{scatter.label}_rows", set(reads), set(values), "\n".join(lines))
    for conn, edge in reads.items():
        state.add_edge(edge.src, edge.src_conn, rows, conn, copy.deepcopy(edge.data))
    return rows, tuple(values)


def bound_nested(node: nodes.NestedSDFG, conn: str) -> tuple[str, str, str]:
    """Replace the writes of ``node`` to its connector ``conn`` by writes of their bounds to three new output scalars,
    which it returns."""
    inner = node.sdfg
    lo, hi, updates = (inner.add_scalar(f"{conn}_{b}", ROW_TYPE, find_new_name=True)[0] for b in BOUND_WCRS)
    for state in inner.states():
        bound_sinks(state, [n for n in state.data_nodes() if n.data == conn], (lo, hi, updates))
    prune_sdfg(inner)
    if conn in inner.arrays and conn not in used_data(inner):
        inner.remove_data(conn, validate=False)
    for bound in (lo, hi, updates):
        node.add_out_connector(bound)
    return lo, hi, updates


def used_data(sdfg: SDFG) -> OrderedSet[str]:
    """Data names referenced by any access node, interstate edge, or control-flow expression in ``sdfg``."""
    return (
        OrderedSet(n.data for st in sdfg.states() for n in st.data_nodes())
        | OrderedSet(name for edge in sdfg.all_interstate_edges() for name in edge.data.read_symbols())
        | OrderedSet(
            str(name)
            for block in sdfg.all_control_flow_blocks()
            for code in block.get_meta_codeblocks()
            for name in code.get_free_symbols()
        )
    )


def prune_sdfg(sdfg: SDFG) -> None:
    """Prune dead writes and code nodes across every state of ``sdfg`` until fixpoint, then drop unused symbols."""
    # A value another state computed for the removed writes is dead there too
    while True:
        count = sum(len(state.nodes()) for state in sdfg.states())
        for state in sdfg.states():
            prune(state, scope_parents(state))
        if sum(len(state.nodes()) for state in sdfg.states()) == count:
            break
    # An index the removed writes read stays assigned on an interstate edge
    RemoveUnusedSymbols().apply_pass(sdfg, {})


def drop_disconnected_outputs(state: SDFGState) -> None:
    """For every surviving nested SDFG in ``state`` whose pruning dropped an output connector, turn that array into a
    local transient inside the nested SDFG and prune any writes to it that are now dead."""
    for node in list(state.nodes()):
        if not isinstance(node, nodes.NestedSDFG):
            continue
        inner = node.sdfg
        disconnected = [
            name
            for name, desc in inner.arrays.items()
            if not desc.transient and name not in node.in_connectors and name not in node.out_connectors
        ]
        if not disconnected:
            continue
        for name in disconnected:
            inner.arrays[name].transient = True
        prune_sdfg(inner)
        used = used_data(inner)
        for name in disconnected:
            if name in inner.arrays and name not in used:
                inner.remove_data(name, validate=False)


def scope_parents(state: SDFGState) -> dict[nodes.EntryNode, nodes.EntryNode]:
    """The entry of the scope around each scope entry of ``state`` that is inside one."""
    scopes = state.scope_dict()
    return {n: scopes[n] for n in state.nodes() if isinstance(n, nodes.EntryNode) and scopes[n] is not None}


def prune(state: SDFGState, parents: dict[nodes.EntryNode, nodes.EntryNode]) -> None:
    """Remove the code nodes whose writes were all removed, the transients written that nothing reads any more, and
    the access nodes left without edges. An empty memlet reads nothing: what a removed node was ordered before stays
    ordered after what fed the node. A scope that read only through removed paths keeps its place under its parent, as
    ``parents`` (:func:`scope_parents`) names it, through an empty edge."""
    while prune_once(state):
        pass
    drop_disconnected_outputs(state)

    def depth(entry: nodes.EntryNode) -> int:
        return 1 + depth(parents[entry]) if entry in parents else 0

    # Innermost first: a parent removed with its last edge comes back, and then needs its own parent
    for entry in sorted(parents, key=depth, reverse=True):
        if entry in state.nodes() and state.in_degree(entry) == 0:
            state.add_nedge(parents[entry], entry, Memlet())


def prune_once(state: SDFGState) -> bool:
    """Remove the nodes :func:`prune` finds dead now; whether there were any."""
    sdfg = state.sdfg
    # A loop or branch condition reads its data too, outside every edge and node
    read = (
        OrderedSet(name for edge in sdfg.all_interstate_edges() for name in edge.data.read_symbols())
        | OrderedSet(
            str(name)
            for block in sdfg.all_control_flow_blocks()
            for code in block.get_meta_codeblocks()
            for name in code.get_free_symbols()
        )
    ) | OrderedSet(
        node.data
        for block in sdfg.states()
        for node in block.data_nodes()
        if any(not e.data.is_empty() for e in block.out_edges(node))
    )
    dead = [
        n
        for n in state.nodes()
        if (isinstance(n, nodes.CodeNode) and all(e.data.is_empty() for e in state.out_edges(n)))
        or (isinstance(n, nodes.AccessNode) and state.degree(n) == 0)
        or (
            isinstance(n, nodes.AccessNode)
            and state.in_degree(n) > 0
            and all(e.data.is_empty() for e in state.out_edges(n))
            and sdfg.arrays[n.data].transient
            and n.data not in read
        )
    ]
    for node in dead:
        if node not in state.nodes():
            continue
        before = OrderedSet(edge.src for edge in state.in_edges(node))
        after = OrderedSet(edge.dst for edge in state.out_edges(node))
        for edge in list(state.in_edges(node)):
            if edge.data.is_empty():
                state.remove_edge(edge)
            else:
                state.remove_memlet_path(edge)
        if node in state.nodes():
            state.remove_node(node)
        for src, dst in itertools.product(before, after):
            if src in state.nodes() and dst in state.nodes() and not state.edges_between(src, dst):
                state.add_nedge(src, dst, Memlet())
    return bool(dead)


def sweep_dead_dataflow(sdfg: SDFG) -> None:
    """Remove the dead dataflow of ``sdfg``, then of each nested SDFG that left."""
    ppl.Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, nodes.NestedSDFG):
                sweep_dead_dataflow(node.sdfg)


def drop_dead_dataflow(state: SDFGState, live: set[str]) -> None:
    """Remove from ``state`` all that does not lead to the data ``live``: the values the removed writes folded and the
    writes to other arrays."""
    sdfg = state.sdfg
    # Names of its own, so that no other state reads what this one computes
    written = OrderedSet(n.data for n in state.data_nodes() if state.in_degree(n) > 0 and n.data not in live)
    renamed = {}
    for name in written:
        desc = copy.deepcopy(sdfg.arrays[name])
        desc.transient = True
        renamed[name] = sdfg.add_datadesc(f"{name}_rows", desc, find_new_name=True)
    state.replace_dict(renamed)
    while True:
        sweep_dead_dataflow(sdfg)
        # A nested SDFG that lost a write may no longer read what the write took
        if not sdfg.apply_transformations_repeated(PruneConnectors, validate=False):
            break
    # A value computed inside a scope for a write that is gone
    prune(state, scope_parents(state))
    used = OrderedSet(node.data for block in sdfg.states() for node in block.data_nodes())
    for name in renamed.values():
        if name not in used:
            sdfg.remove_data(name, validate=False)


def add_pre_pass(state: SDFGState, entry: nodes.MapEntry, targets: list[str]) -> tuple[dict, str]:
    """Ahead of ``state``, a copy of the map ``entry`` that finds the rows of each of ``targets`` the thread's share
    writes and counts the elements it updates; the edge into ``state`` sets per target the symbols ``(lo, n)`` and the
    returned flag: whether the share makes at least ``UPDATES_PER_COPIED_ELEMENT`` updates per element of the rows, for
    every target. Where it does not hold, ``n`` is 0."""
    sdfg = state.sdfg
    bounds, rows, assignments, spans, checks = {}, {}, {}, {}, []
    for name in targets:
        lo, hi, count = (
            sdfg.add_scalar(f"{name}_{b}", ROW_TYPE, transient=True, find_new_name=True)[0] for b in BOUND_WCRS
        )
        lo_sym = sdfg.find_new_symbol(f"{name}_first_row")
        sdfg.add_symbol(lo_sym, ROW_TYPE)
        n_sym = sdfg.find_new_symbol(f"{name}_rows")
        sdfg.add_symbol(n_sym, ROW_TYPE)
        bounds[name], rows[name] = (lo, hi, count), (lo_sym, n_sym)
        spans[name] = f"max(0, {hi} - {lo} + 1)"
        elements = f"{spans[name]} * ({symbolic.symstr(sdfg.arrays[name].strides[0])})"
        checks.append(f"({scatter_privatization.UPDATES_PER_COPIED_ELEMENT} * {elements} <= {count})")
    flag = sdfg.find_new_symbol("private_fold")
    sdfg.add_symbol(flag, dtypes.int32)
    few = " and ".join(checks)
    assignments[flag] = few
    for name, (lo_sym, n_sym) in rows.items():
        assignments[lo_sym] = bounds[name][0]
        assignments[n_sym] = f"(({spans[name]}) if ({few}) else 0)"
    cfg = state.parent_graph
    pre = cfg.add_state_before(
        state, f"{entry.map.label}_rows", is_start_block=cfg.start_block is state, assignments=assignments
    )
    pre_entry = copy_state_contents(state, pre)[entry]
    pre_exit = pre.exit_node(pre_entry)
    for node in pre.nodes():
        if isinstance(node, nodes.NestedSDFG):
            tps.rename_nested(node, "_rows")
    for name, found in bounds.items():
        bound_sinks(pre, list(dict.fromkeys(e.dst for e in pre.out_edges(pre_exit) if e.data.data == name)), found)
        # Start at an empty span: no row is written until a write says so
        first = (symbolic.symstr(sdfg.arrays[name].shape[0]), "-1", "0")
        start_at(pre, pre_entry, f"{name}_no_rows", dict(zip(found, first, strict=True)))
    drop_dead_dataflow(pre, {bound for found in bounds.values() for bound in found})
    # A worksharing loop of the team: the team opens the region
    pre_entry.map.omp_parallel_if = None
    pre_entry.map.schedule = pre_entry.map.schedule.replace(num_threads=0)
    return rows, flag


def start_at(state: SDFGState, entry: nodes.MapEntry, label: str, values: dict[str, str]) -> None:
    """Set each scalar of ``values`` to its value ahead of the map ``entry``."""
    outputs = {f"__{i}" for i in range(len(values))}
    code = "\n".join(f"__{i} = {value}" for i, value in enumerate(values.values()))
    start = state.add_tasklet(label, {}, outputs, code)
    for i, scalar in enumerate(values):
        written = state.add_access(scalar)
        state.add_edge(start, f"__{i}", written, None, Memlet(data=scalar, subset="0"))
        state.add_nedge(written, entry, Memlet())


def copy_in_teams_only(sdfg: SDFG, edge: InterstateEdge, rows: dict[str, tuple[str, str]], flag: str) -> None:
    """Change what ``edge``, out of the pre-pass, assigns: one thread shares its rows with nobody, so it takes no copy."""
    declare_thread_count(sdfg)
    edge.assignments[flag] = f"{TEAM} and ({edge.assignments[flag]})"
    for symbol in (s for pair in rows.values() for s in pair):
        edge.assignments[symbol] = f"(({edge.assignments[symbol]}) if {TEAM} else 0)"


def search_in_teams_only(pre: SDFGState) -> None:
    """Run the pre-pass ``pre`` in a team only. The setup of the add-back, which every run needs, moves ahead of it."""
    cfg = pre.parent_graph
    setups = [n for n in pre.source_nodes() if isinstance(n, nodes.Tasklet) and n.label == COMMIT_SETUP]
    if setups:
        start = cfg.add_state_before(pre, f"{pre.label}_start", is_start_block=cfg.start_block is pre)
    for setter in setups:
        for edge in pre.out_edges(setter):
            start.add_edge(setter, edge.src_conn, edge.dst, None, edge.data)
            pre.remove_node(edge.dst)
        pre.remove_node(setter)
    guard = ConditionalBlock(f"{pre.label}_guard")
    cfg.add_node(guard, is_start_block=cfg.start_block is pre)
    for edge in cfg.in_edges(pre):
        cfg.add_edge(edge.src, guard, edge.data)
    for edge in cfg.out_edges(pre):
        cfg.add_edge(guard, edge.dst, edge.data)
    cfg.remove_node(pre)
    region = ControlFlowRegion(f"{pre.label}_team", sdfg=cfg.sdfg)
    region.add_node(pre, is_start_block=True)
    guard.add_branch(TEAM, region)


def nest_body(state: SDFGState, entry: nodes.MapEntry) -> nodes.NestedSDFG:
    """The body of the map ``entry`` as one nested SDFG."""
    body = state.scope_subgraph(entry, include_entry=False, include_exit=False)
    return helpers.nest_state_subgraph(state.sdfg, state, body, name=f"{entry.map.label}_fold")


def version_fold(
    state: SDFGState,
    fold: nodes.NestedSDFG,
    privates: dict[str, str],
    rows: dict[str, tuple[str, str]],
    flag: str,
    one_thread_alone: bool,
) -> None:
    """Inside ``fold``, the body of a map, fold into the copies ``privates`` where ``flag`` holds, else into the targets
    themselves, with ``one_thread_alone`` without atomics where the program has one thread; the copies leave ``fold``
    and the map as the targets do."""
    sdfg = state.sdfg
    inner = fold.sdfg
    for symbol in (flag, *(s for pair in rows.values() for s in pair)):
        if symbol not in inner.symbols:
            inner.add_symbol(symbol, sdfg.symbols[symbol])
        fold.symbol_mapping[symbol] = symbol
    direct = inner.start_block
    private_state = SDFGState(f"{direct.label}_private", inner)
    copy_state_contents(direct, private_state)
    for node in private_state.nodes():
        if isinstance(node, nodes.NestedSDFG):
            tps.rename_nested(node, "_private")
    exit_node = next(e.dst for e in state.out_edges(fold) if isinstance(e.dst, nodes.MapExit))
    for name, private in privates.items():
        conn = next(e.src_conn for e in state.out_edges(fold) if e.data.data == name)
        desc = copy.deepcopy(sdfg.arrays[private])
        desc.transient = False
        inner.add_datadesc(private, desc)
        writes = [e for e in private_state.edges() if isinstance(e.dst, nodes.AccessNode) and e.dst.data == conn]
        folded, targets = tps.redirect_writes(private_state, writes, private, inner.arrays[conn], rows[name])
        private_state.remove_nodes_from([t for t in dict.fromkeys(targets) if not private_state.degree(t)])
        lo, count = (symbolic.pystr_to_symbolic(r) for r in rows[name])
        span = subsets.Range([(lo, lo + count - 1, 1), *[(0, s - 1, 1) for s in desc.shape[1:]]])
        fold.add_out_connector(private)
        state.add_memlet_path(
            fold, exit_node, state.add_access(private), src_conn=private, memlet=Memlet(data=private, subset=span)
        )
    if one_thread_alone:
        for name in privates:
            tps.split_updates_by_team(direct, next(e.src_conn for e in state.out_edges(fold) if e.data.data == name))
    version_block(direct, "private_or_atomic", (flag, private_state, "private_copy"), (None, direct, "atomics"))


#: Elements of a target one thread adds up before the next thread's block starts: whole cache lines, and few enough that a
#: short span is still shared out.
COMMIT_BLOCK = 256
#: The label of the tasklet that finds the thread's number and the size of its team.
COMMIT_SETUP = "commit_thread"


@dataclass
class TeamTable:
    """What the threads of a team tell each other of their copies of one target: arrays of one element per thread."""

    #: The first element of the target the thread's copy holds, and the one past the last; equal without a copy.
    first: str
    last: str
    #: Where the copy starts.
    rows: str

    @property
    def names(self) -> tuple[str, str, str]:
        return self.first, self.last, self.rows


def add_team_barrier(state: SDFGState, entry: nodes.MapEntry) -> nodes.Tasklet:
    """A barrier of the team behind the worksharing loop ``entry``, placed by hand: in a team that holds one, as after
    :func:`~dace.transformation.passes.cpu_specialization.hoist_parallel_region.join_team`, no loop has its own."""
    barrier = state.add_tasklet(f"{entry.map.label}_barrier", {}, {}, OMP_BARRIER, language=dtypes.Language.CPP)
    state.add_nedge(state.exit_node(entry), barrier, Memlet())
    return barrier


def add_team_table(sdfg: SDFG, target: str, threads: Any) -> TeamTable:
    """The table of the copies of ``target`` for a team of ``threads``, declared in ``sdfg`` as arguments."""
    names = [
        sdfg.add_array(f"{target}_copy_{part}", [threads], dtype, find_new_name=True)[0]
        for part, dtype in (
            ("first", ROW_TYPE),
            ("last", ROW_TYPE),
            ("rows", dtypes.pointer(sdfg.arrays[target].dtype)),
        )
    ]
    return TeamTable(*names)


def add_thread_number(pre: SDFGState, pre_entry: nodes.MapEntry, pre_edge: Any) -> tuple[str, str]:
    """Read the thread's number and the size of its team in ``pre``; returns the symbols ``pre_edge`` assigns them to."""
    sdfg = pre.sdfg
    calls = {"commit_me": "omp_get_thread_num()", "commit_team": "omp_get_num_threads()"}
    code = "\n".join(f"{name}_out = {call}" for name, call in calls.items())
    setup = pre.add_tasklet(COMMIT_SETUP, {}, {f"{name}_out" for name in calls}, code)
    symbols = []
    for name in calls:
        scalar = sdfg.add_scalar(f"{name}_value", ROW_TYPE, transient=True, find_new_name=True)[0]
        symbols.append(sdfg.find_new_symbol(name))
        sdfg.add_symbol(symbols[-1], ROW_TYPE)
        pre_edge.data.assignments[symbols[-1]] = scalar
        written = pre.add_access(scalar)
        pre.add_edge(setup, f"{name}_out", written, None, Memlet(data=scalar, subset="0"))
        pre.add_nedge(written, pre_entry, Memlet())
    return symbols[0], symbols[1]


class AddBack(NamedTuple):
    """The SDFG of :func:`add_back_blocks`, its symbols for the thread and the team, and its argument for the target."""

    sdfg: SDFG
    me: str
    team: str
    elements: str


def add_back_blocks(target: data.Data, table: TeamTable, descs: dict[str, data.Data]) -> AddBack:
    """The part one thread (``me`` of ``team``) has in adding the copies of all threads to the elements ``target``:
    every ``team``-th block of :data:`COMMIT_BLOCK` elements, inside each copy's rows alone. Without any copy it does
    nothing and does not wait::

        for other in 0:team:
            lo, hi = first[other], last[other]
            for start in <the first block of me at or behind lo> : hi : team * COMMIT_BLOCK:
                map k in max(start, lo) : min(start + COMMIT_BLOCK, hi):  target[k] += rows[other][k - lo]
        barrier, if one thread has a copy
    """
    inner = SDFG("add_back")
    taken = {str(name) for name in symbolic.symlist(target.total_size)} | set(table.names)
    own = ("me", "team", "lo", "hi", "own_block", "copied", "other", "start", "k", "elements")
    me, team, lo, hi, own_block, copied, other, start, k, elements = (find_new_name(name, taken) for name in own)
    for name in (me, team, lo, hi, own_block, copied):
        inner.add_symbol(name, ROW_TYPE)
    for name in table.names:
        desc = copy.deepcopy(descs[name])
        desc.transient = False
        inner.add_datadesc(name, desc)
    inner.add_array(elements, [target.total_size], target.dtype, storage=target.storage)

    blocks = counted_loop("blocks", start, f"{own_block} * {COMMIT_BLOCK}", hi, f"{team} * {COMMIT_BLOCK}")
    others = counted_loop("others", other, "0", team)
    bounds, begin = SDFGState("bounds", sdfg=inner), SDFGState("begin", sdfg=inner)
    wait = ControlFlowRegion("wait", sdfg=inner)
    wait.add_state("wait", is_start_block=True).add_tasklet("wait", {}, {}, OMP_BARRIER, language=dtypes.Language.CPP)
    choice = ConditionalBlock("copies")
    choice.add_branch(CodeBlock(f"{copied} != 0"), wait)
    enter = SDFGState("enter", sdfg=inner)
    chain(inner, [enter, others, choice])
    chain(others, [bounds, begin, blocks])
    others.out_edges(bounds)[0].data.assignments.update({lo: f"{table.first}[{other}]", hi: f"{table.last}[{other}]"})
    block = f"{lo} // {COMMIT_BLOCK}"
    others.out_edges(begin)[0].data.assignments.update(
        {
            own_block: f"{block} + ({me} - ({block}) % {team} + {team}) % {team}",
            copied: f"1 if {lo} < {hi} else {copied}",
        }
    )
    inner.out_edges(enter)[0].data.assignments[copied] = "0"

    pointer = dtypes.pointer(target.dtype)
    add = blocks.add_state("add", is_start_block=True)
    entry, leave = add.add_map(
        "add_rows",
        {k: f"max({start}, {lo}):min({start} + {COMMIT_BLOCK}, {hi})"},
        schedule=dtypes.ScheduleType.Sequential,
    )
    # The pointer is read once, ahead of the vector loop
    held, _ = inner.add_scalar(f"{table.rows}_held", pointer, transient=True)
    take = add.add_tasklet("take_copy", {"copy_in": pointer}, {"copy_out": pointer}, "copy_out = copy_in")
    rows = add.add_access(held)
    add.add_edge(add.add_read(table.rows), None, take, "copy_in", Memlet(f"{table.rows}[{other}]"))
    add.add_edge(take, "copy_out", rows, None, Memlet(f"{held}[0]"))
    move = add.add_tasklet("add_row", {"copy_rows": pointer}, {"copy_out"}, f"copy_out = copy_rows[{k} - {lo}]")
    add.add_memlet_path(rows, entry, move, dst_conn="copy_rows", memlet=Memlet(f"{held}[0]"))
    added = Memlet(f"{elements}[{k}]", wcr=SUM_WCR)
    added.wcr_nonatomic = True  # one thread owns the block
    add.add_memlet_path(move, leave, add.add_write(elements), src_conn="copy_out", memlet=added)
    inner.reset_cfg_list()
    return AddBack(inner, me, team, elements)


def add_commit_by_rows(
    state: SDFGState,
    folded: nodes.AccessNode,
    target: nodes.AccessNode,
    rows: tuple[str, str],
    table: TeamTable,
    thread: tuple[str, str],
    folds_done: nodes.Tasklet,
) -> None:
    """Add the copies ``folded`` of all threads to ``target``, its blocks dealt out over the team
    (:func:`add_back_blocks`): every element has one writer, so none needs an atomic. Ahead of the barrier
    ``folds_done``, which ends the atomics of the folds, the thread enters its copy in ``table``. The size of the target
    costs nothing, and the elements read are at most half the updates of the threads. Rows ``[lo, hi)`` are the elements
    ``lo * strides[0]`` to ``hi * strides[0]``: :func:`contiguous_rows` holds for ``target`` (:func:`range_unsupported`),
    and its rows count from 0."""
    sdfg = state.sdfg
    desc = sdfg.arrays[target.data]
    lo, count = (symbolic.pystr_to_symbolic(r) for r in rows)
    row = desc.strides[0]
    pointer = dtypes.pointer(desc.dtype)
    publish = state.add_tasklet(
        f"{target.data}_commit_publish",
        {"commit_copy": pointer},
        {"commit_first": None, "commit_last": None, "commit_rows": None},
        f"commit_first = {symbolic.symstr(lo * row)}\n"
        f"commit_last = {symbolic.symstr((lo + count) * row)}\n"
        "commit_rows = commit_copy",
    )
    span = subsets.Range([(lo, lo + count - 1, 1), *[(0, size - 1, 1) for size in desc.shape[1:]]])
    state.add_edge(folded, None, publish, "commit_copy", Memlet(data=folded.data, subset=span))
    me, team = thread
    blocks = add_back_blocks(desc, table, {name: sdfg.arrays[name] for name in table.names})
    own = {blocks.me: me, blocks.team: team}
    mapping = {name: name for name in sorted(blocks.sdfg.free_symbols) if name not in own} | own
    commit = state.add_nested_sdfg(blocks.sdfg, set(table.names), {blocks.elements}, symbol_mapping=mapping)
    for conn, name in zip(("commit_first", "commit_last", "commit_rows"), table.names, strict=True):
        entered = state.add_access(name)
        state.add_edge(publish, conn, entered, None, Memlet(f"{name}[{me}]"))
        state.add_nedge(entered, folds_done, Memlet())
        state.add_edge(state.add_access(name), None, commit, name, Memlet.from_array(name, sdfg.arrays[name]))
    state.add_nedge(folds_done, commit, Memlet())
    whole = Memlet.from_array(target.data, desc)
    whole.dynamic = True
    if len(desc.shape) == 1:
        state.add_edge(commit, blocks.elements, target, None, whole)
        return
    # The rows are one block of memory (:func:`contiguous_rows`): the threads share it out by elements
    flat, _ = sdfg.add_view(f"{target.data}_elements", [desc.total_size], desc.dtype, desc.storage, find_new_name=True)
    elements = state.add_access(flat)
    state.add_edge(commit, blocks.elements, elements, None, Memlet.from_array(flat, sdfg.arrays[flat]))
    state.add_edge(elements, "views", target, None, whole)


def privatize_ranges(body: SDFG, targets: list[str], inputs: set[str], outputs: set[str]) -> SDFG:
    """``body`` with each of ``targets`` folded into a copy per thread of only the rows the thread writes, or with
    atomics where the thread makes fewer than ``UPDATES_PER_COPIED_ELEMENT`` updates per element of those rows, nested
    in a unit ``CPU_Persistent`` map; ``inputs`` and ``outputs`` are the arrays of the node holding ``body``."""
    reason = range_unsupported(body, targets)
    if reason is not None:
        raise NotImplementedError(f"ScatterReduce {body.name} cannot take range_private: {reason}")
    inner = copy.deepcopy(body)
    state, entry = tps.find_parallel_map(inner)
    entry.map.schedule = dtypes.ScheduleType.CPU_Multicore
    entry.map.omp_simd = False
    team_size = entry.map.schedule.num_threads
    # The pre-pass hands each thread the share it scans
    entry.map.schedule = entry.map.schedule.replace(schedule=dtypes.OMPScheduleType.Static)
    one_thread_alone = tps.one_thread_needs_no_copy(state, entry, targets)
    rows, flag = add_pre_pass(state, entry, targets)
    pre_edge = state.parent_graph.in_edges(state)[0]
    pre = pre_edge.src
    pre_entry = next(
        n
        for n in pre.nodes()
        if isinstance(n, nodes.MapEntry) and pre.entry_node(n) is None and n.map.schedule in tps.CPU_PARALLEL
    )
    if one_thread_alone:
        copy_in_teams_only(inner, pre_edge.data, rows, flag)
    commits = {}
    for name in targets:
        write = next(e for e in state.out_edges(state.exit_node(entry)) if e.data.data == name)
        commits[name] = (tps.fold_wcr(state, write), write.dst)
    fold = nest_body(state, entry)
    privates = {name: tps.add_copy(state, entry, name, commits[name][0], rows[name]) for name in targets}
    version_fold(state, fold, privates, rows, flag, one_thread_alone)
    by_rows = [
        name
        for name in targets
        if not any(shift != 0 for shift in inner.arrays[name].offset)
        and operations.detect_reduction_type(commits[name][0]) is dtypes.ReductionType.Sum
    ]
    tables: dict[str, TeamTable] = {}
    if by_rows:
        declare_thread_count(inner)
        # A team of a size the map fixes may join one of all threads
        threads = symbolic.pystr_to_symbolic(symbolic.NUM_THREADS_SYMBOL)
        threads = sympy.Max(threads, team_size) if team_size else threads
        tables = {name: add_team_table(inner, name, threads) for name in by_rows}
        thread = add_thread_number(pre, pre_entry, pre_edge)
        # No thread enters its copy while another still reads the entries of the scatter before this one
        add_team_barrier(pre, pre_entry)
        # No thread adds to a target, without atomics, while another still folds into it
        folds_done = add_team_barrier(state, entry)
    for name, private in privates.items():
        folded = next(n for n in state.data_nodes() if n.data == private and state.out_degree(n) == 0)
        commit_wcr, target = commits[name]
        if name in tables:
            add_commit_by_rows(state, folded, target, rows[name], tables[name], thread, folds_done)
        else:
            tps.add_commit(state, folded, target, commit_wcr, rows[name])
    if one_thread_alone:
        search_in_teams_only(pre)
    return tps.in_team(
        body.name, inner, entry, inputs, outputs, team_shared=[n for t in tables.values() for n in t.names]
    )
