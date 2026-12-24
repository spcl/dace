# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The range-private lowering of a CPU :class:`~dace.libraries.standard.nodes.scatter_reduce.ScatterReduce` body.

The thread-private lowering gives each thread a copy of the whole target. Here each thread first finds the rows its
share of the map writes and counts its iterations, then folds into a copy of only those rows, if they are no more
than its iterations, else straight into the target with atomics::

    CPU_Persistent map (one team), nested:
        lo = rows; hi = -1; count = 0
        CPU_Multicore map (``omp for``, static): lo = min(lo, row); hi = max(hi, row); count += 1   # no value written
        -> private = rows of [lo, hi] <= count, lo_sym = lo, n_sym = hi - lo + 1 if private else 0
        Sequential map: copy[lo_sym:lo_sym + n_sym] = identity
        CPU_Multicore map (``omp for``, static):
            if private: copy[...] (op)= v        # the copy's offset keeps the row indices
            else: A[...] (op)= v                 # one atomic per write
        Sequential map: A[lo_sym:lo_sym + n_sym] (op)= copy[...]           # one atomic per element

Both worksharing loops are ``schedule(static)`` over the same iterations, so a thread runs the same share in both.
The threads may choose differently: every write to the target inside the region is an atomic of one operator, and
nothing in the region reads it. The test is inside the loop body, as all threads must meet the same worksharing loops.
"""

import copy
import itertools

from ordered_set import OrderedSet

from dace import SDFG, Memlet, data, dtypes, subsets, symbolic
from dace.frontend import operations
from dace.libraries.tileops.nodes.tile_scatter import TileScatter
from dace.sdfg import nodes
from dace.sdfg.construction_utils import copy_state_contents
from dace.sdfg.state import SDFGState
from dace.transformation import helpers
from dace.transformation.passes.analysis import scatter_privatization
from dace.transformation.passes.cpu_specialization import thread_private_scatter as tps
from dace.transformation.passes.loop_specialization import own_local_transients, version_block
from dace.transformation.passes.prune_symbols import RemoveUnusedSymbols

#: The type of the row bounds a thread finds.
ROW_TYPE = dtypes.int64
MIN_WCR = "lambda a, b: min(a, b)"
MAX_WCR = "lambda a, b: max(a, b)"
SUM_WCR = "lambda a, b: a + b"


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
        if not edge.data.is_empty() and edge.data.data not in targets:
            # The pre-pass reruns the body: a second write elsewhere would happen twice
            return f"the map also writes {edge.data.data}"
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


def bound_writes(state: SDFGState, sink: nodes.AccessNode, lo: str, hi: str) -> None:
    """Replace ``sink``, an access node of a target, and the writes into it by writes of the first and the last row each
    would write into the scalars ``lo`` (min) and ``hi`` (max) of the state's SDFG. What ``sink`` was ordered against
    by empty memlets is ordered against the write of ``lo``."""
    roots = [edge for edge in state.in_edges(sink) if not edge.data.is_empty()]
    leaves = [leaf for root in roots for leaf in state.memlet_tree(root).leaves()]
    lo_node, hi_node = state.add_access(lo), state.add_access(hi)
    for leaf in leaves:
        exits = [edge.dst for edge in state.memlet_path(leaf)[:-1]]
        if isinstance(leaf.src, TileScatter):
            sources = scatter_bounds(state, leaf.src, lo_node, hi_node)
        elif isinstance(leaf.src, nodes.NestedSDFG) and tps.all_rows(leaf.data, state.sdfg.arrays[leaf.data.data]):
            inner_lo, inner_hi = bound_nested(leaf.src, leaf.src_conn)
            sources = [(leaf.src, inner_lo, lo_node, MIN_WCR), (leaf.src, inner_hi, hi_node, MAX_WCR)]
        else:
            first, last, unused_step = leaf.data.get_dst_subset(leaf, state)[0]
            # Python, so the symbols the rows read count as used (a C++ tasklet hides them from pruning)
            rows = state.add_tasklet(
                f"{lo}_rows", {}, {"__lo", "__hi"}, f"__lo = {symbolic.symstr(first)}\n__hi = {symbolic.symstr(last)}"
            )
            scope = state.entry_node(leaf.src)
            if scope is not None:
                state.add_nedge(scope, rows, Memlet())
            sources = [(rows, "__lo", lo_node, MIN_WCR), (rows, "__hi", hi_node, MAX_WCR)]
        for src, conn, dst, wcr in sources:
            state.add_memlet_path(src, *exits, dst, src_conn=conn, memlet=Memlet(data=dst.data, subset="0", wcr=wcr))
            # The bounds are the thread's own: no clause, no atomic
            for edge in state.in_edges(dst):
                for path_edge in state.memlet_path(edge):
                    path_edge.data.wcr_nonatomic = True
    parents = scope_parents(state)
    for edge in state.in_edges(sink):
        if edge.data.is_empty():
            state.add_nedge(edge.src, lo_node, Memlet())
    for edge in state.out_edges(sink):
        state.add_nedge(lo_node, edge.dst, Memlet())
    for leaf in leaves:
        state.remove_memlet_path(leaf)
    if sink in state.nodes():
        state.remove_node(sink)
    prune(state, parents)


def scatter_bounds(
    state: SDFGState, scatter: TileScatter, lo_node: nodes.AccessNode, hi_node: nodes.AccessNode
) -> list:
    """The first and the last row the unmasked lanes of ``scatter`` name, as the sources of the writes of the bounds."""
    lanes = range(scatter.widths[0])
    reads = {e.dst_conn: e for e in state.in_edges(scatter) if e.dst_conn in ("_idx_0", "_mask")}
    values = {
        "__lo": ("min", dtypes.max_value(ROW_TYPE)),
        "__hi": ("max", dtypes.min_value(ROW_TYPE)),
    }
    lines = []
    for conn, (pick, none) in values.items():
        lane = "_idx_0[{0}] if _mask[{0}] else " + str(none) if "_mask" in reads else "_idx_0[{0}]"
        lines.append(f"{conn} = {pick}({', '.join(f'({lane.format(i)})' for i in lanes)})")
    rows = state.add_tasklet(f"{scatter.label}_rows", set(reads), set(values), "\n".join(lines))
    for conn, edge in reads.items():
        state.add_edge(edge.src, edge.src_conn, rows, conn, copy.deepcopy(edge.data))
    return [(rows, "__lo", lo_node, MIN_WCR), (rows, "__hi", hi_node, MAX_WCR)]


def bound_nested(node: nodes.NestedSDFG, conn: str) -> tuple[str, str]:
    """Replace the writes of ``node`` to its connector ``conn`` by writes of their row bounds to two new output
    scalars, which it returns."""
    inner = node.sdfg
    lo = inner.add_scalar(f"{conn}_lo", ROW_TYPE, find_new_name=True)[0]
    hi = inner.add_scalar(f"{conn}_hi", ROW_TYPE, find_new_name=True)[0]
    for state in inner.states():
        for sink in [n for n in state.data_nodes() if n.data == conn]:
            bound_writes(state, sink, lo, hi)
    prune_sdfg(inner)
    if conn in inner.arrays and conn not in used_data(inner):
        inner.remove_data(conn, validate=False)
    node.add_out_connector(lo)
    node.add_out_connector(hi)
    return lo, hi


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


def tile_lanes(state: SDFGState, entry: nodes.MapEntry) -> int:
    """The elements one iteration of the map ``entry`` scatters: the lanes of a tile scatter in its body, else one."""
    inside = list(state.scope_subgraph(entry, include_entry=False, include_exit=False).nodes())
    for node in list(inside):
        if isinstance(node, nodes.NestedSDFG):
            inside += [inner for inner, _ in node.sdfg.all_nodes_recursive()]
    return max((node.widths[0] for node in inside if isinstance(node, TileScatter)), default=1)


def add_pre_pass(state: SDFGState, entry: nodes.MapEntry, targets: list[str]) -> tuple[dict, str]:
    """Ahead of ``state``, a copy of the map ``entry`` that finds the rows of each of ``targets`` the thread's share
    writes and counts its iterations; the edge into ``state`` sets per target the symbols ``(lo, n)`` and the returned
    flag: whether no target takes more rows than the share has iterations. Where it does not hold, ``n`` is 0."""
    sdfg = state.sdfg
    bounds, rows, assignments, spans = {}, {}, {}, {}
    lanes = tile_lanes(state, entry)
    for name in targets:
        lo = sdfg.add_scalar(f"{name}_lo", ROW_TYPE, transient=True, find_new_name=True)[0]
        hi = sdfg.add_scalar(f"{name}_hi", ROW_TYPE, transient=True, find_new_name=True)[0]
        lo_sym = sdfg.find_new_symbol(f"{name}_first_row")
        sdfg.add_symbol(lo_sym, ROW_TYPE)
        n_sym = sdfg.find_new_symbol(f"{name}_rows")
        sdfg.add_symbol(n_sym, ROW_TYPE)
        bounds[name], rows[name] = (lo, hi), (lo_sym, n_sym)
        spans[name] = f"max(0, {hi} - {lo} + 1)"
    count = sdfg.add_scalar("share_iterations", ROW_TYPE, transient=True, find_new_name=True)[0]
    flag = sdfg.find_new_symbol("private_fold")
    sdfg.add_symbol(flag, dtypes.int32)
    few = " and ".join(f"({span} <= {count})" for span in spans.values())
    assignments[flag] = few
    for name, (lo_sym, n_sym) in rows.items():
        assignments[lo_sym] = bounds[name][0]
        assignments[n_sym] = f"(({spans[name]}) if ({few}) else 0)"
    cfg = state.parent_graph
    pre = cfg.add_state_before(
        state, f"{entry.map.label}_rows", is_start_block=cfg.start_block is state, assignments=assignments
    )
    pre_entry = copy_state_contents(state, pre)[entry]
    own_local_transients(state, [pre])
    pre_exit = pre.exit_node(pre_entry)
    for node in pre.nodes():
        if isinstance(node, nodes.NestedSDFG):
            tps.rename_nested(node, "_rows")
    for name, (lo, hi) in bounds.items():
        sinks = list(dict.fromkeys(e.dst for e in pre.out_edges(pre_exit) if e.data.data == name))
        for sink in sinks:
            bound_writes(pre, sink, lo, hi)
        # Start at an empty span: no row is written until a write says so
        start_at(pre, pre_entry, f"{name}_no_rows", {lo: symbolic.symstr(sdfg.arrays[name].shape[0]), hi: "-1"})
    # Rows are compared with elements scattered, not with iterations of a tiled map
    start_at(pre, pre_entry, "no_iterations", {count: "0"})
    one = pre.add_tasklet("one_iteration", {}, {"__one"}, f"__one = {lanes}")
    pre.add_nedge(pre_entry, one, Memlet())
    pre.add_memlet_path(
        one,
        pre_exit,
        pre.add_access(count),
        src_conn="__one",
        memlet=Memlet(data=count, subset="0", wcr=SUM_WCR, wcr_nonatomic=True),
    )
    # A worksharing loop of the team: the team opens the region
    pre_entry.map.omp_parallel_if = None
    pre_entry.map.omp_num_threads = 0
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
) -> None:
    """Inside ``fold``, the body of a map, fold into the copies ``privates`` where ``flag`` holds, else into the targets
    themselves; the copies leave ``fold`` and the map as the targets do."""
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
    version_block(direct, "private_or_atomic", (flag, private_state, "private_copy"), (None, direct, "atomics"))


def privatize_ranges(body: SDFG, targets: list[str], inputs: set[str], outputs: set[str]) -> SDFG:
    """``body`` with each of ``targets`` folded into a copy per thread of only the rows the thread writes, or with
    atomics where those rows outnumber the thread's iterations, nested in a unit ``CPU_Persistent`` map; ``inputs`` and
    ``outputs`` are the arrays of the node holding ``body``."""
    reason = range_unsupported(body, targets)
    if reason is not None:
        raise NotImplementedError(f"ScatterReduce {body.name} cannot take range_private: {reason}")
    inner = copy.deepcopy(body)
    state, entry = tps.find_parallel_map(inner)
    entry.map.schedule = dtypes.ScheduleType.CPU_Multicore
    entry.map.omp_simd = False
    # The pre-pass hands each thread the share it scans
    entry.map.omp_schedule = dtypes.OMPScheduleType.Static
    rows, flag = add_pre_pass(state, entry, targets)
    commits = {}
    for name in targets:
        write = next(e for e in state.out_edges(state.exit_node(entry)) if e.data.data == name)
        commits[name] = (tps.fold_wcr(state, write), write.dst)
    fold = nest_body(state, entry)
    privates = {name: tps.add_copy(state, entry, name, commits[name][0], rows[name]) for name in targets}
    version_fold(state, fold, privates, rows, flag)
    for name, private in privates.items():
        folded = next(n for n in state.data_nodes() if n.data == private and state.out_degree(n) == 0)
        commit_wcr, target = commits[name]
        tps.add_commit(state, folded, target, commit_wcr, rows[name])
    return tps.in_team(body.name, inner, entry, inputs, outputs)
