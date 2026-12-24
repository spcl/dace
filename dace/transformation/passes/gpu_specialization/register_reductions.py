# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A sum that one thread computes in a loop is kept in a register.

A sequential map in a kernel reducing into one array element (``out[i] += coef[n, i] * a[nbr[n, i]]`` over the
neighbours ``n``) otherwise stores to device memory, atomically, once per iteration. The map reduces into a register
scalar and the element is written once. A constant the same scope stores into the element ahead of the map seeds the
scalar, and the write is then a plain store; without one the scalar starts at the identity of the reduction and is
combined into the element with the reduction itself.
"""

import copy
from typing import Any

from dace import SDFG, dtypes, subsets
from dace.frontend.operations import detect_reduction_type
from dace.memlet import Memlet
from dace.sdfg import SDFGState, nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.scope import is_devicelevel_gpu
from dace.transformation.passes.canonicalize.reduce_absorbs_init import stored_constant


def constant_seed(
    state: SDFGState, map_entry: nodes.MapEntry, outer_exit: nodes.MapExit, data: str, slot: subsets.Subset
) -> tuple[MultiConnectorEdge[Memlet], Any] | None:
    """The write of a constant into ``slot`` that the enclosing scope orders ahead of the map, and the constant."""
    for edge in state.in_edges(outer_exit):
        tasklet = edge.src
        if not isinstance(tasklet, nodes.Tasklet) or edge.data.data != data or edge.data.subset != slot:
            continue
        value = stored_constant(tasklet)
        if value is not None and edge.data.wcr is None and map_entry in state.bfs_nodes(tasklet):
            return edge, value
    return None


def reduce_in_register(state: SDFGState, map_exit: nodes.MapExit, wcr_edge: MultiConnectorEdge[Memlet]) -> bool:
    """Rewrite one sequential map's reduction into an array element as a reduction into a register scalar."""
    conn = wcr_edge.dst_conn
    if wcr_edge.data.wcr is None or not conn or not conn.startswith("IN_"):
        return False
    map_entry = state.entry_node(map_exit)
    outer_entry = state.entry_node(map_entry)
    out_edges = [e for e in state.out_edges(map_exit) if e.src_conn == "OUT_" + conn[3:]]
    if outer_entry is None or len(out_edges) != 1 or not isinstance(out_edges[0].dst, nodes.MapExit):
        return False
    oedge, outer_exit = out_edges[0], out_edges[0].dst
    data, slot, wcr = oedge.data.data, wcr_edge.data.subset, wcr_edge.data.wcr
    if slot is None or slot.num_elements() != 1 or slot.free_symbols & set(map_entry.map.params):
        return False
    inner = [e for e in state.memlet_path(wcr_edge) if e.dst is map_exit or isinstance(e.dst, nodes.MapExit)]
    inner = inner[: inner.index(wcr_edge) + 1]
    if any(isinstance(e.src, nodes.NestedSDFG) or e.data.data != data or e.data.subset != slot for e in inner):
        return False

    path = state.memlet_path(oedge)
    seed = constant_seed(state, map_entry, outer_exit, data, slot)
    # The register holds the element's value while the map runs: nothing else in the enclosing scope may see it.
    known = {*state.memlet_path(wcr_edge), *path}
    if seed is not None:
        known.update(state.memlet_path(seed[0]))
    scope = state.scope_subgraph(outer_entry, include_entry=True, include_exit=True)
    if any(e.data.data == data and e not in known for e in scope.edges()):
        return False

    desc = state.sdfg.arrays[data]
    if seed is None:
        value = dtypes.reduction_identity(desc.dtype, detect_reduction_type(wcr))
        if value is None:
            return False
    else:
        value = seed[1]

    name = state.sdfg.add_scalar(
        f"_reg_{data}", desc.dtype, storage=dtypes.StorageType.Register, transient=True, find_new_name=True
    )[0]

    def element() -> subsets.Range:
        return subsets.Range([(0, 0, 1)])

    start = state.add_access(name)
    if seed is None:
        init = state.add_tasklet(f"seed{name}", {}, {"__out"}, f"__out = {value}")
        state.add_nedge(outer_entry, init, Memlet())
    else:
        init = seed[0].src
    init_conn = "__out" if seed is None else seed[0].src_conn
    state.add_edge(init, init_conn, start, None, Memlet(data=name, subset=element()))
    state.add_nedge(start, map_entry, Memlet())
    for edge in inner:
        edge.data.data, edge.data.subset = name, element()
    total = state.add_access(name)
    state.add_edge(map_exit, oedge.src_conn, total, None, Memlet(data=name, subset=element(), wcr=wcr))
    written = Memlet(data=data, subset=copy.deepcopy(slot), wcr=None if seed is not None else wcr)
    state.add_edge(total, None, outer_exit, oedge.dst_conn, written)
    state.remove_edge(oedge)
    if seed is not None:
        # One plain store per element: the outer scopes carry a write, no reduction.
        for edge in path[1:]:
            edge.data.wcr = None
        state.remove_memlet_path(seed[0], remove_orphans=False)
    return True


def reduce_in_registers(sdfg: SDFG) -> int:
    """:func:`reduce_in_register` for every sequential map of a kernel. :returns: how many reductions moved."""
    count = 0
    for state in [s for sd in sdfg.all_sdfgs_recursive() for s in sd.states()]:
        for map_exit in [n for n in state.nodes() if isinstance(n, nodes.MapExit)]:
            if map_exit.map.schedule != dtypes.ScheduleType.Sequential or not is_devicelevel_gpu(
                state.sdfg, state, map_exit
            ):
                continue
            count += sum(reduce_in_register(state, map_exit, e) for e in list(state.in_edges(map_exit)))
    return count
