# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The thread-private lowering of a CPU :class:`~dace.libraries.standard.nodes.scatter_reduce.ScatterReduce` body.

The body is a parallel CPU map folding into a scatter target with a WCR. Each thread of one OpenMP team folds into a
copy of its own, then commits it with one atomic per element::

    CPU_Persistent map (one team, ``#pragma omp parallel``) over the body, nested:
        Sequential map: copy[:] = identity      # the copy is local to the nested body: one per thread
        CPU_Multicore map (``#pragma omp for``): copy[...] (op)= v
        Sequential map: A[:] (op)= copy[:]      # one atomic per element and thread

The team is opened the way :mod:`~dace.transformation.passes.cpu_specialization.hoist_parallel_region` opens it, so the
map keeps its iteration distribution.
"""

import copy

from ordered_set import OrderedSet

from dace import SDFG, Memlet, data, dtypes, subsets, symbolic
from dace.frontend import operations
from dace.libraries.standard.nodes.state_scan import declare_thread_count
from dace.libraries.tileops.nodes.tile_scatter import TileScatter
from dace.sdfg import nodes
from dace.sdfg.construction_utils import copy_state_contents
from dace.sdfg.graph import MultiConnectorEdge, SubgraphView
from dace.sdfg.state import SDFGState
from dace.transformation.helpers import nest_state_subgraph
from dace.transformation.interstate.move_loop_into_map import wrap_code_node_in_unit_map
from dace.transformation.passes.analysis.scatter_privatization import same_layout
from dace.transformation.passes.analysis.scatter_reductions import data_dependent_scatter_wcr_edge
from dace.transformation.passes.canonicalize.normalization.normalize_wcr import NormalizeWCR
from dace.transformation.passes.gpu_specialization.scatter_reduce_lowering import element_subset, written_tree
from dace.transformation.passes.loop_specialization import version_block

#: The schedules of the parallel CPU map of a scatter body.
CPU_PARALLEL = (dtypes.ScheduleType.CPU_Multicore, dtypes.ScheduleType.Default)


def find_parallel_map(body: SDFG) -> tuple[SDFGState, nodes.MapEntry]:
    """The one top-level parallel CPU map of ``body`` and its state."""
    found = [
        (state, node)
        for state in body.states()
        for node in state.nodes()
        if isinstance(node, nodes.MapEntry) and state.entry_node(node) is None and node.map.schedule in CPU_PARALLEL
    ]
    if len(found) != 1:
        raise ValueError(f"A CPU scatter body holds one top-level parallel map, not {len(found)}")
    return found[0]


def sequential_walk(state: SDFGState, label: str, total) -> tuple[nodes.MapEntry, nodes.MapExit, str]:
    """A sequential map over the ``total`` elements of a copy, and its parameter."""
    param = f"{label}_k"
    entry, exit_node = state.add_map(label, {param: f"0:{total}"}, schedule=dtypes.ScheduleType.Sequential)
    return entry, exit_node, param


def fold_wcr(state: SDFGState, edge) -> str:
    """The WCR the writes behind the map exit edge ``edge`` fold with: on their memlets, or inside the nested SDFG
    that scatters (its outer edges are plain)."""
    for written in written_tree(state, edge):
        if written.data.wcr is not None:
            return written.data.wcr
        if isinstance(written.src, nodes.NestedSDFG):
            inner = data_dependent_scatter_wcr_edge(written.src, written.src_conn)
            if inner is not None:
                return inner.data.wcr
    raise ValueError(f"No write of {edge.data.data} folds with a WCR")


def span_element(k: str, desc, lo) -> subsets.Range:
    """The element the flat index ``k`` names in the rows of ``desc`` from row ``lo`` on."""
    index = element_subset(k, desc, [])
    first = index[0][0] + symbolic.pystr_to_symbolic(str(lo))
    return subsets.Range([(first, first, 1), *index.ranges[1:]])


def all_rows(memlet: Memlet, desc) -> bool:
    """Whether ``memlet`` spans every row of ``desc``."""
    first, last, unused_step = memlet.subset[0]
    return symbolic.equal(first, 0) is True and symbolic.equal(last, desc.shape[0] - 1) is True


def span_rows(memlet: Memlet, desc, lo, count) -> None:
    """Narrow ``memlet``, if it spans every row of ``desc``, to the ``count`` rows from ``lo``."""
    if all_rows(memlet, desc):
        memlet.subset[0] = (lo, lo + count - 1, memlet.subset[0][2])


def rename_nested(node: nodes.NestedSDFG, suffix: str) -> None:
    """Give ``node`` and every nested SDFG below it a unique name of their own, as a copy that changes them needs: the
    generated code names a nested SDFG's function by it."""
    if node.unique_name:
        node.unique_name += suffix
    for inner, unused_parent in node.sdfg.all_nodes_recursive():
        if isinstance(inner, nodes.NestedSDFG) and inner.unique_name:
            inner.unique_name += suffix


def mark_alone(edge: MultiConnectorEdge[Memlet]) -> None:
    """Mark the fold ``edge`` makes non-atomic. A tile scatter holds its own fold and picks its elements at run time,
    which its memlet has to say: two lanes may hit one element, so no SIMD loop may run it."""
    if isinstance(edge.src, TileScatter):
        edge.src.nonatomic = True
        edge.data.wcr_nonatomic = True
        edge.data.dynamic = True
    elif edge.data.wcr is not None:
        edge.data.wcr_nonatomic = True


def fold_alone(node: nodes.NestedSDFG, conn: str) -> None:
    """Mark non-atomic every fold ``node`` makes, at any depth, into the array behind its connector ``conn``, which one
    thread alone writes."""
    for state in node.sdfg.states():
        for edge in state.edges():
            if edge.data.data != conn:
                continue
            mark_alone(edge)
            if isinstance(edge.src, nodes.NestedSDFG) and edge.src_conn is not None:
                fold_alone(edge.src, edge.src_conn)


def retype_nested(node: nodes.NestedSDFG, conn: str, private, desc, rows: tuple[str, str]) -> None:
    """Give the array of ``node`` behind ``conn``, which held all rows of ``desc``, the rows of ``private`` instead,
    in every SDFG nested below that passes it on."""
    inner = node.sdfg
    inner_desc = copy.deepcopy(private)
    inner_desc.transient = False
    inner.arrays[conn] = inner_desc
    for symbol in rows:
        if symbol not in inner.symbols:
            inner.add_symbol(symbol, private.shape[0].dtype if symbolic.issymbolic(private.shape[0]) else dtypes.int64)
        node.symbol_mapping[symbol] = symbol
    lo, count = (symbolic.pystr_to_symbolic(r) for r in rows)
    for state in inner.states():
        for edge in state.edges():
            if edge.data.data != conn:
                continue
            span_rows(edge.data, desc, lo, count)
            if isinstance(edge.src, nodes.NestedSDFG) and edge.src_conn is not None:
                retype_nested(edge.src, edge.src_conn, private, desc, rows)
            if isinstance(edge.dst, nodes.NestedSDFG) and edge.dst_conn is not None:
                retype_nested(edge.dst, edge.dst_conn, private, desc, rows)


def atomic_updates(state: SDFGState, name: str) -> list[tuple[SDFGState, MultiConnectorEdge[Memlet]]]:
    """The edges that fold into the array ``name`` of ``state`` with an atomic, at any depth, each with its state."""
    found = []
    for edge in state.edges():
        if edge.data.data != name or isinstance(edge.src, nodes.ExitNode):
            continue
        if isinstance(edge.src, nodes.NestedSDFG):
            for inner in edge.src.sdfg.states():
                found += atomic_updates(inner, edge.src_conn)
        elif edge.data.wcr is not None and not edge.data.wcr_nonatomic:
            found.append((state, edge))
    return found


def splits_by_team(edge: MultiConnectorEdge[Memlet]) -> bool:
    """Whether :func:`split_updates_by_team` can give the update ``edge`` a plain form: one a code node makes, or a copy of
    one element. A tile scatter reads a mask that has to stay in its state."""
    if isinstance(edge.src, nodes.AccessNode):
        return edge.data.subset.num_elements() == 1
    return isinstance(edge.src, nodes.CodeNode) and not isinstance(edge.src, TileScatter)


def split_updates_by_team(state: SDFGState, name: str) -> None:
    """Give each atomic update of the array ``name`` in ``state``, at any depth, that can have one (:func:`splits_by_team`)
    a plain form too, which runs where the program has one thread. The test is around the update alone, inside its loop,
    so a team runs the loop it ran before (pic_sort_migrate, one thread: 0.29 ms with row search, copy and atomics,
    0.09 ms with this)."""
    updates = OrderedSet()
    for owner, edge in atomic_updates(state, name):
        if splits_by_team(edge):
            updates.add((owner, name_update(owner, edge) if isinstance(edge.src, nodes.AccessNode) else edge.src))
    for owner, update in updates:
        version_update(owner, update)


def one_thread_needs_no_copy(state: SDFGState, entry: nodes.MapEntry, targets: list[str]) -> bool:
    """Whether a program of one thread can fold into ``targets`` itself, without a copy or an atomic, in the map ``entry``
    of ``state``: every update has a plain form (:func:`splits_by_team`). A team of a size the map fixes can have more
    threads than the program."""
    updates = [edge for target in targets for _, edge in atomic_updates(state, target)]
    return not entry.map.omp_num_threads and all(splits_by_team(edge) for edge in updates)


def name_update(state: SDFGState, edge: MultiConnectorEdge[Memlet]) -> nodes.Tasklet:
    """Make the copy of one element that ``edge`` folds a tasklet of its own; returns it."""
    source = edge.src.data
    read = edge.data.get_src_subset(edge, state) or subsets.Range.from_array(state.sdfg.arrays[source])
    write = copy.deepcopy(edge.data)
    write.subset, write.other_subset = copy.deepcopy(edge.data.get_dst_subset(edge, state)), None
    update = state.add_tasklet(f"{source}_update", {"__inp"}, {"__out"}, "__out = __inp")
    state.add_edge(edge.src, edge.src_conn, update, "__inp", Memlet(data=source, subset=read))
    state.add_edge(update, "__out", edge.dst, edge.dst_conn, write)
    state.remove_edge(edge)
    return update


def version_update(state: SDFGState, update: nodes.CodeNode) -> None:
    """Nest the node ``update``, which folds into its outputs, as ``if (one thread) update else update with atomics``."""
    nested = nest_state_subgraph(state.sdfg, state, SubgraphView(state, [update]), name=f"{update.label}_update")
    inner = nested.sdfg
    declare_thread_count(inner)
    atomic = inner.start_block
    alone = SDFGState(f"{atomic.label}_alone", inner)
    copy_state_contents(atomic, alone)
    for edge in alone.edges():
        mark_alone(edge)
    version_block(
        atomic, "team", (f"{symbolic.NUM_THREADS_SYMBOL} == 1", alone, "one_thread"), (None, atomic, "atomic_update")
    )


def add_copy(
    state: SDFGState, entry: nodes.MapEntry, name: str, commit_wcr: str, rows: tuple[str, str] | None = None
) -> str:
    """A copy of ``name`` local to the body, filled with the identity of its fold ``commit_wcr`` before the thread's share
    of the map ``entry``; returns its name. With ``rows``, the symbols ``(lo, n)`` of the rows the thread writes, the copy holds
    only those ``n`` rows from ``lo``."""
    sdfg = state.sdfg
    desc = sdfg.arrays[name]
    redtype = operations.detect_reduction_type(commit_wcr)
    if rows is None:
        lo, shape, offset, total = 0, desc.shape, None, desc.total_size
        storage = dtypes.StorageType.CPU_Heap
    else:
        lo, count = (symbolic.pystr_to_symbolic(r) for r in rows)
        # The copy keeps the array's row indices: its offset moves row lo to its start
        shape = [count, *desc.shape[1:]]
        offset = [-lo, *[0] * (len(desc.shape) - 1)]
        total = count * desc.strides[0]
        # Stack VLA per thread: avoids per-call heap arena trim/mmap_lock/page-fault storms across the team
        storage = dtypes.StorageType.Register(force=True)
    private = sdfg.add_array(
        f"{name}_{'thread' if rows is None else 'range'}_private",
        shape,
        desc.dtype,
        strides=desc.strides,
        offset=offset,
        total_size=total,
        storage=storage,
        transient=True,
        find_new_name=True,
    )[0]

    # The thread fills its copy with the identity before its share of the map, walking its axes directly (no div/mod)
    ranges = {f"{private}_init_i{dim}": f"0:{extent}" for dim, extent in enumerate(shape)}
    init, init_exit = state.add_map(f"{private}_init", ranges, schedule=dtypes.ScheduleType.Sequential)
    indices = [symbolic.pystr_to_symbolic(param) for param in ranges]
    indices[0] = indices[0] + lo
    subset = subsets.Range([(idx, idx, 1) for idx in indices])
    identity = NormalizeWCR.identity_literal(dtypes.reduction_identity(desc.dtype, redtype), desc.dtype)
    fill = state.add_tasklet(f"{private}_identity", {}, {"__out"}, f"__out = {identity}")
    initialized = state.add_access(private)
    state.add_nedge(init, fill, Memlet())
    state.add_memlet_path(fill, init_exit, initialized, src_conn="__out", memlet=Memlet(data=private, subset=subset))
    state.add_nedge(initialized, entry, Memlet())
    return private


def redirect_writes(
    state: SDFGState, writes: list, private: str, desc: data.Data, rows: tuple[str, str] | None = None
) -> tuple[nodes.AccessNode, list]:
    """Make the writes ``writes``, edges into access nodes of an array laid out as ``desc``, fold into ``private``
    without atomics; returns the access node of ``private`` they end in and the access nodes they left."""
    sdfg = state.sdfg
    if rows is not None:
        lo, count = (symbolic.pystr_to_symbolic(r) for r in rows)
    folded = state.add_access(private)
    targets = []
    for edge in writes:
        for written in written_tree(state, edge):
            written.data.data = private
            written.data.wcr_nonatomic = True
            # A nest whose array is laid out as the target, whatever rows its memlet names, holds the copy's rows
            # instead (its descriptor must match the copy's); one with an array of its own keeps it
            whole = (
                rows is not None
                and isinstance(written.src, nodes.NestedSDFG)
                and same_layout(written.src.sdfg.arrays[written.src_conn], desc)
            )
            if rows is not None:
                span_rows(written.data, desc, lo, count)
            # A nested scatter folds inside: its own WCR lands on the copy too
            if isinstance(written.src, nodes.NestedSDFG):
                fold_alone(written.src, written.src_conn)
                if whole:
                    rename_nested(written.src, "_range")
                    retype_nested(written.src, written.src_conn, sdfg.arrays[private], desc, rows)
        state.add_edge(edge.src, edge.src_conn, folded, None, edge.data)
        targets.append(edge.dst)
        state.remove_edge(edge)
    return folded, targets


def add_commit(
    state: SDFGState,
    folded: nodes.AccessNode,
    target: nodes.AccessNode,
    commit_wcr: str,
    rows: tuple[str, str] | None = None,
) -> None:
    """Fold the copy ``folded`` into ``target``, one atomic per element."""
    sdfg = state.sdfg
    private, name = folded.data, target.data
    desc = sdfg.arrays[name]
    lo = 0 if rows is None else symbolic.pystr_to_symbolic(rows[0])
    commit, commit_exit, k = sequential_walk(state, f"{private}_commit", sdfg.arrays[private].total_size)
    move = state.add_tasklet(f"{private}_commit_move", {"__inp"}, {"__out"}, "__out = __inp")
    state.add_memlet_path(
        folded, commit, move, dst_conn="__inp", memlet=Memlet(data=private, subset=span_element(k, desc, lo))
    )
    state.add_memlet_path(
        move,
        commit_exit,
        target,
        src_conn="__out",
        memlet=Memlet(data=name, subset=span_element(k, desc, lo), wcr=commit_wcr),
    )


def lower_target(state: SDFGState, entry: nodes.MapEntry, name: str) -> None:
    """Fold the writes of the map ``entry`` to ``name`` into a copy local to the body (:func:`add_copy`), committed
    after the map."""
    desc = state.sdfg.arrays[name]
    writes = [e for e in state.out_edges(state.exit_node(entry)) if e.data.data == name]
    commit_wcr = fold_wcr(state, writes[0])
    private = add_copy(state, entry, name, commit_wcr)
    # The map's own writes fold into the copy, which no other thread touches
    folded, targets = redirect_writes(state, writes, private, desc)
    add_commit(state, folded, targets[0], commit_wcr)
    for target in targets:
        if target is not targets[0] and not state.degree(target):
            state.remove_node(target)


def privatize_threads(body: SDFG, targets: list[str], inputs: set[str], outputs: set[str]) -> SDFG:
    """``body`` with each of ``targets`` folded into a copy per thread of one OpenMP team, nested in a unit
    ``CPU_Persistent`` map; ``inputs`` and ``outputs`` are the arrays of the node holding ``body``."""
    inner = copy.deepcopy(body)
    state, entry = find_parallel_map(inner)
    entry.map.schedule = dtypes.ScheduleType.CPU_Multicore
    # The folds into the copy are plain read-modify-writes: two lanes of one vector may hit one element
    entry.map.omp_simd = False
    for name in targets:
        lower_target(state, entry, name)
    return in_team(body.name, inner, entry, inputs, outputs)


def in_team(
    label: str,
    inner: SDFG,
    entry: nodes.MapEntry,
    inputs: set[str],
    outputs: set[str],
    team_shared: list[str] | None = None,
) -> SDFG:
    """``inner``, whose parallel map is ``entry``, nested in a unit ``CPU_Persistent`` map that opens one OpenMP team
    where the map's own region did; ``inputs`` and ``outputs`` are the arrays of the node holding it. Arrays named in
    ``team_shared`` are allocated once in the outer SDFG before the team opens so every thread shares one instance."""
    outer = SDFG(f"{label}_team")
    # The team declares what the body assumes of the symbols it maps, so the nesting proves those facts
    repo = inner.symbol_repo
    mapped = sorted(inner.free_symbols)
    for name in mapped:
        if name in inner.symbols:
            scale = symbolic.Scale.SMALL if name in repo.small else symbolic.Scale.DEFAULT
            predicates = repo.params.predicates.get(name, frozenset())
            outer.add_symbol(name, inner.symbols[name], predicates=predicates, scale=scale)
    for relation in repo.params.relations:
        if symbolic.relation_names(relation) <= set(outer.symbols):
            outer.symbol_repo.add_relation(relation, source=repo.params.source(relation))
    shared = list(team_shared or ())
    for name in sorted(set(inputs) | set(outputs)):
        outer.add_datadesc(name, copy.deepcopy(inner.arrays[name]))
    for name in shared:
        shared_desc = copy.deepcopy(inner.arrays[name])
        shared_desc.transient = True
        shared_desc.storage = dtypes.StorageType.Register(force=True)
        outer.add_datadesc(name, shared_desc)
    team_state = outer.add_state(f"{label}_team", is_start_block=True)
    nested_outputs = sorted(set(outputs) | set(shared))
    nested = team_state.add_nested_sdfg(
        inner,
        dict.fromkeys(sorted(inputs)),
        dict.fromkeys(nested_outputs),
        symbol_mapping={symbol: symbol for symbol in mapped},
    )
    for name in sorted(inputs):
        team_state.add_edge(team_state.add_read(name), None, nested, name, Memlet.from_array(name, outer.arrays[name]))
    for name in nested_outputs:
        team_state.add_edge(nested, name, team_state.add_write(name), None, Memlet.from_array(name, outer.arrays[name]))
    team = wrap_code_node_in_unit_map(team_state, nested, dtypes.ScheduleType.CPU_Persistent, "_team")[0]
    # The team opens where the map's own region did, on as many threads
    team.map.omp_parallel_if = entry.map.omp_parallel_if
    team.map.omp_num_threads = entry.map.omp_num_threads
    entry.map.omp_parallel_if = None
    entry.map.omp_num_threads = 0
    return outer
