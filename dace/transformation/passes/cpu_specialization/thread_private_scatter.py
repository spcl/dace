# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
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

from dace import SDFG, Memlet, dtypes
from dace.frontend import operations
from dace.sdfg import nodes
from dace.sdfg.state import SDFGState
from dace.transformation.interstate.move_loop_into_map import wrap_code_node_in_unit_map
from dace.transformation.passes.analysis import block_private_scatter as bps
from dace.transformation.passes.analysis.scatter_reductions import data_dependent_scatter_wcr_edge
from dace.transformation.passes.gpu_specialization.scatter_reduce_lowering import element_subset, written_tree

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


def inner_tree(sdfg: SDFG, edge) -> list:
    """The memlet path of ``edge``, a WCR write inside a nested SDFG, to the sink of its connector."""
    state = next(st for st in sdfg.states() if edge in st.edges())
    return list(state.memlet_path(edge))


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


def lower_target(state: SDFGState, entry: nodes.MapEntry, name: str) -> None:
    """Fold the writes of the map ``entry`` to ``name`` into a copy local to the body, committed after the map."""
    sdfg = state.sdfg
    desc = sdfg.arrays[name]
    exit_node = state.exit_node(entry)
    writes = [e for e in state.out_edges(exit_node) if e.data.data == name]
    commit_wcr = fold_wcr(state, writes[0])
    redtype = operations.detect_reduction_type(commit_wcr)
    private = sdfg.add_array(
        f"{name}_thread_private",
        desc.shape,
        desc.dtype,
        strides=desc.strides,
        total_size=desc.total_size,
        storage=dtypes.StorageType.CPU_Heap,
        transient=True,
        find_new_name=True,
    )[0]
    total = desc.total_size

    # The thread fills its copy with the identity before its share of the map
    init, init_exit, k = sequential_walk(state, f"{private}_init", total)
    identity = bps.identity_literal(desc.dtype, redtype)
    fill = state.add_tasklet(f"{private}_identity", {}, {"__out"}, f"__out = {identity};", language=dtypes.Language.CPP)
    initialized = state.add_access(private)
    state.add_nedge(init, fill, Memlet())
    state.add_memlet_path(
        fill, init_exit, initialized, src_conn="__out", memlet=Memlet(data=private, subset=element_subset(k, desc, []))
    )
    state.add_nedge(initialized, entry, Memlet())

    # The map's own writes fold into the copy, which no other thread touches
    folded = state.add_access(private)
    targets = []
    for edge in writes:
        for written in written_tree(state, edge):
            written.data.data = private
            written.data.wcr_nonatomic = True
            # A nested scatter folds inside: its own WCR lands on the copy too
            if isinstance(written.src, nodes.NestedSDFG):
                inner = data_dependent_scatter_wcr_edge(written.src, written.src_conn)
                if inner is not None:
                    for inner_edge in inner_tree(written.src.sdfg, inner):
                        inner_edge.data.wcr_nonatomic = True
        state.add_edge(edge.src, edge.src_conn, folded, None, edge.data)
        targets.append(edge.dst)
        state.remove_edge(edge)

    # One atomic per element commits it
    commit, commit_exit, k = sequential_walk(state, f"{private}_commit", total)
    move = state.add_tasklet(f"{private}_commit_move", {"__inp"}, {"__out"}, "__out = __inp")
    state.add_memlet_path(
        folded, commit, move, dst_conn="__inp", memlet=Memlet(data=private, subset=element_subset(k, desc, []))
    )
    state.add_memlet_path(
        move,
        commit_exit,
        targets[0],
        src_conn="__out",
        memlet=Memlet(data=name, subset=element_subset(k, desc, []), wcr=commit_wcr),
    )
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

    outer = SDFG(f"{body.name}_team")
    for name in sorted(set(inputs) | set(outputs)):
        outer.add_datadesc(name, copy.deepcopy(inner.arrays[name]))
    for name, dtype in inner.symbols.items():
        outer.add_symbol(name, dtype)
    team_state = outer.add_state(f"{body.name}_team", is_start_block=True)
    nested = team_state.add_nested_sdfg(
        inner,
        dict.fromkeys(sorted(inputs)),
        dict.fromkeys(sorted(outputs)),
        symbol_mapping={symbol: symbol for symbol in sorted(inner.free_symbols)},
    )
    for name in sorted(inputs):
        team_state.add_edge(team_state.add_read(name), None, nested, name, Memlet.from_array(name, outer.arrays[name]))
    for name in sorted(outputs):
        team_state.add_edge(nested, name, team_state.add_write(name), None, Memlet.from_array(name, outer.arrays[name]))
    team = wrap_code_node_in_unit_map(team_state, nested, dtypes.ScheduleType.CPU_Persistent, "_team")[0]
    # The team opens where the map's own region did, on as many threads
    team.map.omp_parallel_if = entry.map.omp_parallel_if
    team.map.omp_num_threads = entry.map.omp_num_threads
    entry.map.omp_parallel_if = None
    entry.map.omp_num_threads = 0
    return outer
