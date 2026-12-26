# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Split the reduced axes of a map off into an inner ``Sequential`` map, so the owner axes outside update their
elements alone (:mod:`~dace.transformation.passes.analysis.owner_axes`): the CPU shares the owner axes out over its
team, the GPU makes them a kernel's threads."""

import copy

from dace import Memlet, dtypes, subsets, symbolic
from dace.frontend.operations import detect_reduction_type
from dace.sdfg import dealias, nodes
from dace.sdfg.state import SDFGState
from dace.transformation.dataflow import MapDimShuffle, MapExpansion
from dace.transformation.dataflow.local_storage import OutLocalStorage
from dace.transformation.dataflow.map_fusion_helper import scope_accesses


def split_off_reduced_axes(
    state: SDFGState, entry: nodes.MapEntry, indexing: set[str], scatters: list[tuple[nodes.NestedSDFG, str, str]]
) -> None:
    """Move the ``indexing`` axes of ``entry`` to the front and the others into an inner ``Sequential`` map; mark
    the injective ``scatters`` non-atomic (:func:`mark_nonatomic`) and accumulate in registers
    (:func:`accumulate_in_registers`). ``entry`` keeps the indexing axes and its schedule."""
    order = [p for p in entry.map.params if p in indexing] + [p for p in entry.map.params if p not in indexing]
    if order != entry.map.params:
        MapDimShuffle.apply_to(state.sdfg, map_entry=entry, options={"parameters": order}, save=False)
    MapExpansion.apply_to(
        state.sdfg,
        map_entry=entry,
        options={"inner_schedule": dtypes.ScheduleType.Sequential, "split_at": len(indexing)},
        save=False,
    )
    mark_nonatomic(state, entry, scatters)
    accumulate_in_registers(state, entry)


def mark_nonatomic(state: SDFGState, entry: nodes.MapEntry, scatters: list[tuple[nodes.NestedSDFG, str, str]]) -> None:
    """Marks non-atomic each scatter of ``scatters``: its writes in the nested SDFG and the edges out of ``entry``'s
    exit. With the distinct axes shared out and the others walked in order inside, no two threads update
    one element. The edges of the inner sequential maps keep their marks, so their loop notes still name the
    reduction."""
    names = {name for nsdfg, conn, name in scatters}
    for edge in state.out_edges(state.exit_node(entry)):
        if edge.data.wcr is not None and edge.data.data in names:
            edge.data.wcr_nonatomic = True
    for nsdfg, conn, scattered in scatters:
        for inner in nsdfg.sdfg.states():
            for edge in inner.edges():
                if edge.data.wcr is not None and edge.data.data == conn:
                    edge.data.wcr_nonatomic = True


def extra_exits_droppable(state: SDFGState, outer_exit: nodes.MapExit, group: list, name: str) -> bool:
    """Whether every edge of ``group[1:]`` either shares ``group[0]``'s exit connector or uses an exit connector
    that writes only to the same target node (or a sink access node of ``name``) with no other writers."""
    first_conn = group[0].dst_conn
    if all(edge.dst_conn == first_conn for edge in group[1:]):
        return True
    first_out = "OUT_" + first_conn[3:] if first_conn and first_conn.startswith("IN_") else None
    first_dsts = {edge.dst for edge in state.out_edges_by_connector(outer_exit, first_out)} if first_out else set()
    grouped = set(group)
    for edge in group[1:]:
        conn = edge.dst_conn
        if conn == first_conn:
            continue
        if conn is None or not conn.startswith("IN_"):
            return False
        if any(in_edge not in grouped for in_edge in state.in_edges_by_connector(outer_exit, conn)):
            return False
        out_conn = "OUT_" + conn[3:]
        for out_edge in state.out_edges_by_connector(outer_exit, out_conn):
            dst = out_edge.dst
            if dst in first_dsts:
                continue
            if not (isinstance(dst, nodes.AccessNode) and dst.data == name and state.out_degree(dst) == 0):
                return False
    return True


def redirect_extra_accumulations(
    state: SDFGState,
    inner_exit: nodes.MapExit,
    outer_exit: nodes.MapExit,
    acc: nodes.AccessNode,
    extras: list,
    offset: subsets.Range,
) -> None:
    """Route additional WCR edges targeting the same element into ``acc`` and drop any now-empty exit connectors."""
    for extra in extras:
        to_acc = copy.deepcopy(extra.data)
        extra_dst_conn = extra.dst_conn
        state.remove_edge(extra)
        new_edge = state.add_edge(inner_exit, extra.src_conn, acc, None, to_acc)
        moved = list(state.memlet_tree(new_edge))
        for tree_edge in moved:
            tree_edge.data.subset.offset(offset, True)
            tree_edge.data.data = acc.data
        dealias.rebase_reconnected_edges(moved, offset)
        if extra_dst_conn is not None and not list(state.in_edges_by_connector(outer_exit, extra_dst_conn)):
            out_conn = "OUT_" + extra_dst_conn[3:]
            for out_edge in list(state.out_edges_by_connector(outer_exit, out_conn)):
                dst_node = out_edge.dst
                state.remove_edge(out_edge)
                if isinstance(dst_node, nodes.AccessNode) and state.degree(dst_node) == 0:
                    state.remove_node(dst_node)
            outer_exit.remove_in_connector(extra_dst_conn)
            outer_exit.remove_out_connector(out_conn)


def accumulate_in_registers(state: SDFGState, entry: nodes.MapEntry) -> None:
    """Accumulate every write-conflict-resolved output of the inner map ``entry`` walks its reduced axes in into a
    ``Register`` transient seeded with the operator's identity, resolved into the output once per iteration of
    ``entry``: every reduced iteration updates the same elements, so the sum stays in a register, not in memory
    (examinimd's per-atom force over its neighbours; fused multi-direction stencils). Not for an output the scope also
    reads."""
    sdfg, outer_exit = state.sdfg, state.exit_node(entry)
    inner = next(e.dst for e in state.out_edges(entry) if isinstance(e.dst, nodes.MapEntry))
    inner_exit = state.exit_node(inner)
    read = {name for name, unused_memlet in scope_accesses(state, entry, outer_exit)[0]}
    groups: dict[str, list] = {}
    for edge in state.edges_between(inner_exit, outer_exit):
        if not edge.data.is_empty():
            groups.setdefault(edge.data.data, []).append(edge)
    for name, group in groups.items():
        if None in read or name in read:
            continue
        if any(e.data.wcr is None or e.data.dynamic for e in group):
            continue
        kind = detect_reduction_type(group[0].data.wcr)
        if any(detect_reduction_type(e.data.wcr) != kind for e in group):
            continue
        identity = dtypes.reduction_identity(sdfg.arrays[name].dtype, kind)
        if identity is None:
            continue
        subset = group[0].data.subset
        # A register holds a literal number of elements: not a scatter's whole row (``out[j, idx[j, i]]``)
        if symbolic.issymbolic(subset.num_elements()) or any(e.data.subset != subset for e in group[1:]):
            continue
        if len(group) > 1 and not extra_exits_droppable(state, outer_exit, group, name):
            continue
        acc = OutLocalStorage.apply_to(
            sdfg, {"array": name, "prefix": "__acc_"}, verify=False, save=False, node_a=inner_exit, node_b=outer_exit
        )
        if len(group) > 1:
            offset = subsets.Range.from_indices([r[0] for r in subset])
            redirect_extra_accumulations(state, inner_exit, outer_exit, acc, group[1:], offset)
        shape = sdfg.arrays[acc.data].shape
        sdfg.arrays[acc.data].storage = dtypes.StorageType.Register
        ranges = {f"__a{d}": f"0:{size}" for d, size in enumerate(shape) if size != 1}
        index = ", ".join(f"__a{d}" if size != 1 else "0" for d, size in enumerate(shape))
        seeded = state.add_access(acc.data)
        out = {"__out": Memlet(f"{acc.data}[{index}]")}
        if ranges:
            unused_tasklet, first, unused_exit = state.add_mapped_tasklet(
                "accumulator_init",
                ranges,
                {},
                f"__out = {identity}",
                out,
                external_edges=True,
                output_nodes={acc.data: seeded},
                schedule=dtypes.ScheduleType.Sequential,
            )
        else:
            first = state.add_tasklet("accumulator_init", {}, {"__out"}, f"__out = {identity}")
            state.add_edge(first, "__out", seeded, None, out["__out"])
        state.add_nedge(entry, first, Memlet())
        state.add_nedge(seeded, inner, Memlet())
