# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Split a map whose body is per-iteration work beside an inner map into one kernel per part.

The canonical form fuses ``for i: s[i] = f(y[i]); for j: c[i, j] = g(a[i, j])`` into one ``i`` map around the work
and a ``j`` map. On GPU that nest is an ``[N]`` kernel whose threads walk ``j`` serially (or, once the outer map is
read as a host map, a loop of launches). :class:`ContiguousAxisToThreads` turns such a nest into one ``[N, M]``
kernel when the per-iteration work only feeds the inner map: it recomputes the work per lane. Work whose result
leaves the map (``s[i]``) cannot be recomputed per lane, and that pass refuses it. Here
:class:`~dace.transformation.dataflow.MapFission` splits such a map into a map per part, and the perfect nests it
leaves collapse: an ``[N]`` kernel for ``s`` and an ``[N, M]`` kernel for ``c``. What only feeds the inner map (a
guard's ``y_index = y[i]``) first sinks into it, as ContiguousAxisToThreads sinks it, so fission does not give it a
kernel and an ``[N]`` buffer of its own.
"""

import copy
from typing import Any

from dace import SDFG, Memlet, dtypes
from dace.sdfg import nodes, propagation
from dace.sdfg.state import SDFGState
from dace.sdfg.utils import data_in_edges
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.dataflow import MapCollapse, MapFission
from dace.transformation.passes.gpu_specialization.block_tile_kernels import coalesced_by_the_kernel
from dace.transformation.passes.gpu_specialization.contiguous_axis_to_threads import (
    rewire_forwarded,
    sink_node,
    sink_plan,
)


def imperfect(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Whether ``entry``'s top-level map holds an inner map and, beside it, a tasklet that writes out of the map and
    reads nothing an inner map computes: fission would store such a result (a row sum) to an ``[N]`` buffer between
    kernels, where one kernel with a block per row keeps it on chip."""
    if state.entry_node(entry) is not None or entry.map.schedule != dtypes.ScheduleType.Default:
        return False
    children = state.scope_children()[entry]
    inner_exits = [state.exit_node(n) for n in children if isinstance(n, nodes.MapEntry)]
    if not inner_exits:
        return False
    exit_node = state.exit_node(entry)
    members = set(children)
    # A zero fill stays with the inner map folding into it when one block per row keeps the sum on chip (a row
    # kernel) or each thread walks a one-axis fold itself (the kernel's threads coalesce it, GEMM's ``k``). A fold over
    # several axes splits off as a kernel of its own that takes the lanes.
    inner_entries = [n for n in children if isinstance(n, nodes.MapEntry)]
    keeps_fold = len(entry.map.params) == 1 or all(
        len(inner.map.params) == 1 and coalesced_by_the_kernel(state, entry, inner) for inner in inner_entries
    )
    folded = (
        {e.data.data for x in inner_exits for e in state.out_edges(x) if not e.data.is_empty()} if keeps_fold else set()
    )
    leaving = [
        n
        for n in children
        if isinstance(n, nodes.Tasklet)
        and any(e.dst is exit_node and e.data.data not in folded for e in state.out_edges(n))
    ]
    return bool(leaving) and not any(reaches(state, x, n, members) for x in inner_exits for n in leaving)


def reaches(state: SDFGState, start: nodes.Node, target: nodes.Node, members: set[nodes.Node]) -> bool:
    """Whether ``target`` is reachable from ``start`` through ``members``."""
    seen, frontier = {start}, [start]
    while frontier:
        for edge in state.out_edges(frontier.pop()):
            if edge.dst is target:
                return True
            if edge.dst in members and edge.dst not in seen:
                seen.add(edge.dst)
                frontier.append(edge.dst)
    return False


def outer_load(state: SDFGState, node: nodes.Node, outer: nodes.MapEntry) -> nodes.Tasklet | None:
    """The copy tasklet that loads scalar ``node`` from ``outer``'s entry (``__out = __in`` of one element), if any."""
    if not isinstance(node, nodes.AccessNode) or state.in_degree(node) != 1:
        return None
    load = state.in_edges(node)[0].src
    if not isinstance(load, nodes.Tasklet) or load.code.as_string.strip() != "__out = __in":
        return None
    feeds = data_in_edges(state, load)
    return load if len(feeds) == 1 and feeds[0].src is outer else None


def clone_shared_loads(sdfg: SDFG, state: SDFGState, outer: nodes.MapEntry, inner: nodes.MapEntry) -> None:
    """Give the inner side of ``outer``'s body its own copy of each one-element load that work leaving the map shares
    with it: a load per lane is cheaper than the buffer and kernel fission would give it."""
    outer_exit = state.exit_node(outer)
    members = set(state.scope_children()[outer]) - {inner, state.exit_node(inner), outer_exit}
    for node in list(members):
        load = outer_load(state, node, outer)
        if load is None or not reaches(state, node, outer_exit, members):
            continue
        inner_side = [
            e for e in state.out_edges(node) if e.dst is inner or not reaches(state, e.dst, outer_exit, members)
        ]
        if not inner_side:
            continue
        desc = sdfg.arrays[node.data]
        name = sdfg.add_scalar(node.data, desc.dtype, desc.storage, transient=True, find_new_name=True)[0]
        twin, scalar = state.add_tasklet(load.label, {"__in"}, {"__out"}, "__out = __in"), state.add_access(name)
        feed = next(e for e in state.in_edges(load) if not e.data.is_empty())
        state.add_edge(outer, feed.src_conn, twin, "__in", copy.deepcopy(feed.data))
        state.add_edge(twin, "__out", scalar, None, Memlet(data=name, subset="0"))
        for edge in inner_side:
            moved = state.add_edge(scalar, None, edge.dst, edge.dst_conn, copy.deepcopy(edge.data))
            for tree_edge in state.memlet_tree(moved):
                if tree_edge.data.data == node.data:
                    tree_edge.data.data = name
            state.remove_edge(edge)
        # One reader left: the load shares nothing and would be a kernel of its own after fission
        if state.out_degree(node) == 1 and isinstance(state.out_edges(node)[0].dst, nodes.Tasklet):
            reader = state.out_edges(node)[0]
            state.add_edge(outer, feed.src_conn, reader.dst, reader.dst_conn, copy.deepcopy(feed.data))
            state.remove_node(node)
            state.remove_node(load)


def sink_inner_prep(sdfg: SDFG, state: SDFGState, outer: nodes.MapEntry) -> None:
    """Sink into the one inner map of ``outer`` the work of ``outer``'s body that feeds only that map."""
    children = state.scope_children()[outer]
    inners = [c for c in children if isinstance(c, nodes.MapEntry)]
    if len(inners) != 1:
        return
    inner = inners[0]
    clone_shared_loads(sdfg, state, outer, inner)
    children = state.scope_children()[outer]
    outer_exit, inner_exit = state.exit_node(outer), state.exit_node(inner)
    members = {c for c in children if c not in (inner, inner_exit, outer_exit)}
    prep = [n for n in members if reaches(state, n, inner, members) and not reaches(state, n, outer_exit, members)]
    ends = (outer, inner, outer_exit)
    plan = sink_plan(state, sdfg, ends, prep) if prep else None
    if plan is None:
        return
    forwarded, sunk = plan
    for node in forwarded:
        rewire_forwarded(state, node, outer, inner)
    for node in sunk:
        sink_node(state, node, ends, inner_exit)
    for node in sunk:
        if state.in_degree(node) == 0:
            state.add_edge(inner, None, node, None, Memlet())
        if state.out_degree(node) == 0:
            state.add_edge(node, None, inner_exit, None, Memlet())


@transformation.explicit_cf_compatible
class FissionImperfectKernels(ppl.Pass):
    """Split every top-level map that holds an inner map beside work leaving the map; see the module docstring."""

    CATEGORY: str = "GPU Specialization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Scopes | ppl.Modifies.Nodes | ppl.Modifies.Memlets | ppl.Modifies.Descriptors

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        split = 0
        touched: list[SDFG] = []
        for nested in sdfg.all_sdfgs_recursive():
            for state in nested.states():
                for entry in [n for n in state.nodes() if isinstance(n, nodes.MapEntry) and imperfect(state, n)]:
                    sink_inner_prep(nested, state, entry)
                    if MapFission.can_be_applied_to(nested, map_entry=entry):
                        MapFission.apply_to(nested, verify=False, annotate=False, map_entry=entry)
                        split += 1
                        touched.append(nested)
        # The split parts are perfect nests now. Propagated once per SDFG split, not after every split map
        for nested in dict.fromkeys(touched):
            propagation.propagate_memlets_sdfg(nested)
            nested.apply_transformations_repeated(MapCollapse, validate=False)
        return split or None
