# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Make the contiguous axis of an imperfect device nest the thread dimension.

A kernel whose outer map walks a strided axis and whose inner map walks the unit-stride axis::

    GPU_Device map k:        # one thread per k
        per-k work           # pass-through reads, scalar chains
        map l (Sequential):  # l indexes the unit-stride dimension
            body(k, l)

runs one thread per row, each walking its row serially, so a warp touches as many rows as it has
lanes. This pass sinks the per-k work into the ``l`` map, recomputing it per lane, and collapses
the two maps into one ``GPU_Device`` map over ``[k, l]``, the axes before ``l`` in stride order. The last parameter becomes
``threadIdx.x``, so adjacent threads touch adjacent elements.

Legality of the sink. Per-k work is either an access node that only forwards data from the outer
entry to the inner entry (rewired, no data moves), or a side-effect-free tasklet / size-1
``Register`` transient chain that

* reads, through the outer entry, single elements of data nothing in the nest writes -- a
  per-lane recompute must see the value the single per-k evaluation saw, and must stay O(1)
  (a per-k reduction over a row is not re-run in every lane);
* writes only transients that no node outside the chain accesses (per-iteration private), and
  feeds its results only to the inner map.

An inner map over ``SMALL`` axes stays a loop in each thread, and a ``SMALL`` outer axis leaves the collapsed grid for a
loop inside it. Anything else between the two entries (a nested map such as a per-k reduction, a nested SDFG, a
larger buffer), an inner map with provably fewer iterations than a warp (one thread walks it),
any node between the two exits, a write-conflict-resolved output of the inner
map, or an inner range that depends on the outer parameters is refused, leaving the graph
untouched. The inner map's last parameter must be the one that indexes the unit-stride
dimension of the device-memory accesses in its body, and no outer parameter may index it.
"""

import copy
from typing import Any

from ordered_set import OrderedSet

from dace import SDFG, Memlet, SDFGState, dtypes, properties, symbolic
from dace.optionals import required
from dace.sdfg import nodes
from dace.sdfg.state import SymbolResolver
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow.map_collapse import MapCollapse
from dace.transformation.helpers import extract_map_dims, fixed_block_size, permute_map, redirect_edge, small_map_axes
from dace.transformation.passes.analysis.owner_axes import owned_by_iteration
from dace.transformation.passes.gpu_specialization.order_kernel_axes import depends_on_order
from dace.transformation.passes.minimize_access_strides import access_begins, min_stride_order

#: The lanes of one warp
WARP_THREADS = 32


def statically_narrower_than_warp(entry: nodes.MapEntry) -> bool:
    """Whether ``entry`` provably has fewer iterations than one warp has lanes (a symbolic size is assumed big)."""
    return (entry.map.range.num_elements() < WARP_THREADS) == True


SERIAL_OR_DEVICE = (dtypes.ScheduleType.Sequential, dtypes.ScheduleType.Default, dtypes.ScheduleType.GPU_Device)
SINKABLE_STORAGE = (dtypes.StorageType.Register, dtypes.StorageType.Default)


def unit_stride_param(state: SDFGState, sdfg: SDFG, outer: nodes.MapEntry, inner: nodes.MapEntry) -> str | None:
    outer_params = OrderedSet(outer.map.params)
    inner_params = OrderedSet(inner.map.params)
    found = OrderedSet()
    # Accesses inside a nested body count too: its boundary memlets often cover whole arrays
    for desc, memlet, begins in access_begins(state.scope_subgraph(inner).edges(), sdfg):
        if desc.storage == dtypes.StorageType.Register:
            continue
        for dim, stride in enumerate(desc.strides):
            if stride != 1:
                continue
            names = OrderedSet(str(s) for s in symbolic.symlist(begins[dim]))
            if names & outer_params:
                return None
            found |= names & inner_params
    return found[0] if len(found) == 1 else None


def forwards_exit(
    state: SDFGState,
    node: nodes.Node,
    outer: nodes.MapEntry,
    inner: nodes.MapEntry,
    inner_exit: nodes.MapExit,
    outer_exit: nodes.MapExit,
) -> bool:
    """Whether ``node`` is a pass-through (or sibling zero-fill sink) output access node between ``inner_exit`` and
    ``outer_exit`` whose WCR edges (if any) each update a distinct element per ``(outer, inner)`` iteration."""
    if not isinstance(node, nodes.AccessNode) or state.in_degree(node) == 0 or state.out_degree(node) > 1:
        return False
    in_edges = state.in_edges(node)
    if state.out_degree(node) == 1:
        out_edge = state.out_edges(node)[0]
        if out_edge.dst is not outer_exit or out_edge.data.is_empty() or out_edge.data.wcr is not None:
            return False
        if out_edge.data.data != node.data or out_edge.data.other_subset is not None:
            return False
    elif not any(
        not oe.data.is_empty() and oe.data.data == node.data and oe.data.wcr is None
        for oe in state.in_edges(outer_exit)
    ):
        return False
    if any(
        e.src is not inner_exit
        or e.data.is_empty()
        or e.data.data != node.data
        or e.data.other_subset is not None
        or not (e.src_conn and e.src_conn.startswith("OUT_"))
        for e in in_edges
    ):
        return False
    all_params = list(outer.map.params) + list(inner.map.params)
    all_ranges = {
        **dict(zip(outer.map.params, outer.map.range.ndrange())),
        **dict(zip(inner.map.params, inner.map.range.ndrange())),
    }
    for e in in_edges:
        in_conn = "IN_" + e.src_conn[len("OUT_") :]
        inner_in = list(state.in_edges_by_connector(inner_exit, in_conn))
        has_wcr = e.data.wcr is not None or any(ie.data.wcr is not None for ie in inner_in)
        if not has_wcr:
            continue
        if not inner_in or any(
            ie.data.dynamic or not owned_by_iteration(ie.data.subset, all_params, all_ranges) for ie in inner_in
        ):
            return False
        # ``A[i, j] += x`` beside ``A[i, j + 1] += y``: each is distinct per iteration, and two threads still meet
        owned = inner_in[0].data
        if any(w.data.data == owned.data and w.data.subset != owned.subset for w in state.in_edges(inner_exit)):
            return False
    return True


def mark_inner_wcr_nonatomic(state: SDFGState, inner_exit: nodes.MapExit, out_conn: str) -> None:
    """Mark every WCR edge along the memlet paths feeding ``inner_exit:IN_<conn>`` as non-atomic."""
    in_conn = "IN_" + out_conn[len("OUT_") :]
    for ie in state.in_edges_by_connector(inner_exit, in_conn):
        for edge in state.memlet_path(ie):
            if edge.data.wcr is not None:
                edge.data.wcr_nonatomic = True


def rewire_forwarded_exit(
    state: SDFGState, node: nodes.AccessNode, inner_exit: nodes.MapExit, outer_exit: nodes.MapExit
) -> None:
    """Bypass a pass-through (or sibling sink) epilogue ``AccessNode`` between ``inner_exit`` and ``outer_exit``."""
    in_edges = list(state.in_edges(node))
    if state.out_degree(node) == 1:
        out_edge = state.out_edges(node)[0]
        dst_conn = out_edge.dst_conn
        assert dst_conn and dst_conn.startswith("IN_")
        base_out_conn = "OUT_" + dst_conn[len("IN_") :]
        outer_out_edges = list(state.out_edges_by_connector(outer_exit, base_out_conn))
        reuse_first = True
    else:
        # Sibling sink node (e.g. a fused zero-fill to ``out`` alongside a WCR write to ``out``): route onto fresh
        # connectors on ``outer_exit`` targeting the same external destination as the forwarded ``out`` connector.
        matching_in = next(
            oe for oe in state.in_edges(outer_exit) if not oe.data.is_empty() and oe.data.data == node.data
        )
        dst_conn = matching_in.dst_conn
        assert dst_conn and dst_conn.startswith("IN_")
        base_out_conn = "OUT_" + dst_conn[len("IN_") :]
        outer_out_edges = list(state.out_edges_by_connector(outer_exit, base_out_conn))
        reuse_first = False
    for idx, ie in enumerate(in_edges):
        in_conn = "IN_" + ie.src_conn[len("OUT_") :]
        if ie.data.wcr is not None or any(
            e.data.wcr is not None for e in state.in_edges_by_connector(inner_exit, in_conn)
        ):
            mark_inner_wcr_nonatomic(state, inner_exit, ie.src_conn)
        mem = copy.deepcopy(ie.data)
        if mem.wcr is not None:
            mem.wcr_nonatomic = True
        if idx == 0 and reuse_first:
            state.add_edge(inner_exit, ie.src_conn, outer_exit, dst_conn, mem)
            if mem.wcr is not None:
                for oe in outer_out_edges:
                    oe.data.wcr = mem.wcr
                    oe.data.wcr_nonatomic = True
        else:
            conn = outer_exit.next_connector()
            outer_exit.add_in_connector("IN_" + conn)
            outer_exit.add_out_connector("OUT_" + conn)
            state.add_edge(inner_exit, ie.src_conn, outer_exit, "IN_" + conn, mem)
            for oe in outer_out_edges:
                oem = copy.deepcopy(oe.data)
                if mem.wcr is not None:
                    oem.wcr = mem.wcr
                    oem.wcr_nonatomic = True
                else:
                    oem.wcr = None
                    oem.wcr_nonatomic = False
                state.add_edge(outer_exit, "OUT_" + conn, oe.dst, oe.dst_conn, oem)
    state.remove_node(node)


def exits_adjacent(
    state: SDFGState,
    outer_exit: nodes.MapExit,
    inner_exit: nodes.MapExit,
    prologue: list[nodes.Node],
    epilogue: list[nodes.Node] = (),
) -> bool:
    for e in state.out_edges(inner_exit):
        if e.dst in epilogue:
            continue
        if e.dst is not outer_exit or e.data.wcr is not None:
            return False
    return all(
        e.src is inner_exit or e.src in epilogue or (e.src in prologue and e.data.is_empty())
        for e in state.in_edges(outer_exit)
    )


def forwards(state: SDFGState, node: nodes.Node, outer: nodes.MapEntry, inner: nodes.MapEntry) -> bool:
    if not isinstance(node, nodes.AccessNode) or state.in_degree(node) != 1 or state.out_degree(node) == 0:
        return False
    edges = [*state.in_edges(node), *state.out_edges(node)]
    ends_ok = state.in_edges(node)[0].src is outer and all(e.dst is inner for e in state.out_edges(node))
    return ends_ok and all(
        not e.data.is_empty() and e.data.data == node.data and e.data.other_subset is None and e.data.wcr is None
        for e in edges
    )


def written_in_scope(state: SDFGState, outer: nodes.MapEntry) -> OrderedSet:
    written = OrderedSet()
    for edge in state.scope_subgraph(outer).edges():
        if edge.data.is_empty():
            continue
        if isinstance(edge.dst, nodes.AccessNode):
            written.add(edge.dst.data)
        elif isinstance(edge.dst, nodes.ExitNode):
            written.add(edge.data.data)
    return written


def private_to(sdfg: SDFG, name: str, members: list[nodes.Node]) -> bool:
    for state in sdfg.states():
        if any(n.data == name and n not in members for n in state.data_nodes()):
            return False
    return all(name not in e.data.read_symbols() for e in sdfg.all_interstate_edges(recursive=True))


def sinkable_node(sdfg: SDFG, node: nodes.Node, members: list[nodes.Node]) -> bool:
    if isinstance(node, nodes.Tasklet):
        return not node.has_side_effects(sdfg)
    if not isinstance(node, nodes.AccessNode):
        return False
    desc = node.desc(sdfg)
    return (
        desc.transient
        and desc.total_size == 1
        and desc.storage in SINKABLE_STORAGE
        and private_to(sdfg, node.data, members)
    )


def sink_edges_legal(
    state: SDFGState, node: nodes.Node, members: list[nodes.Node], ends: tuple[nodes.Node, ...], written: OrderedSet
) -> bool:
    outer, inner, outer_exit = ends
    for edge in state.in_edges(node):
        if edge.data.wcr is not None or (edge.src is not outer and edge.src not in members):
            return False
        if edge.src is not outer or edge.data.is_empty():
            continue
        if (
            edge.data.data in written
            or not isinstance(node, nodes.Tasklet)
            or required(edge.data.subset).num_elements() != 1
        ):
            return False
    for edge in state.out_edges(node):
        if edge.data.wcr is not None:
            return False
        if edge.dst in members or (edge.dst is outer_exit and edge.data.is_empty()):
            continue
        if edge.dst is not inner:
            return False
        feeds = isinstance(node, nodes.AccessNode) and edge.data.data == node.data and edge.data.other_subset is None
        if not (edge.data.is_empty() or feeds):
            return False
    return True


def sink_plan(
    state: SDFGState, sdfg: SDFG, ends: tuple[nodes.Node, ...], prologue: list[nodes.Node]
) -> tuple[list[nodes.Node], list[nodes.Node]] | None:
    outer, inner, _ = ends
    forwarded = [n for n in prologue if forwards(state, n, outer, inner)]
    sunk = [n for n in prologue if n not in forwarded]
    if not sunk:
        return forwarded, sunk
    written = written_in_scope(state, outer)
    for node in sunk:
        if not sinkable_node(sdfg, node, sunk) or not sink_edges_legal(state, node, sunk, ends, written):
            return None
    return forwarded, sunk


def rewire_forwarded(state: SDFGState, node: nodes.AccessNode, outer: nodes.MapEntry, inner: nodes.MapEntry):
    source = state.in_edges(node)[0]
    for edge in state.out_edges(node):
        state.add_edge(outer, source.src_conn, inner, edge.dst_conn, copy.deepcopy(edge.data))
    state.remove_node(node)


def sink_node(state: SDFGState, node: nodes.Node, ends: tuple[nodes.Node, ...], inner_exit: nodes.MapExit):
    outer, inner, outer_exit = ends
    for edge in list(state.in_edges(node)):
        if edge.src is not outer:
            continue
        if edge.data.is_empty():
            redirect_edge(state, edge, new_src=inner)
            continue
        conn = inner.next_connector()
        inner.add_in_connector("IN_" + conn)
        inner.add_out_connector("OUT_" + conn)
        state.add_edge(outer, edge.src_conn, inner, "IN_" + conn, copy.deepcopy(edge.data))
        redirect_edge(state, edge, new_src=inner, new_src_conn="OUT_" + conn)
    for edge in list(state.out_edges(node)):
        if edge.dst is outer_exit:
            redirect_edge(state, edge, new_dst=inner_exit)
        elif edge.dst is inner:
            if not edge.data.is_empty():
                conn = edge.dst_conn[len("IN_") :]
                for use in list(state.out_edges_by_connector(inner, "OUT_" + conn)):
                    state.add_edge(node, edge.src_conn, use.dst, use.dst_conn, copy.deepcopy(use.data))
                    state.remove_edge(use)
                inner.remove_in_connector(edge.dst_conn)
                inner.remove_out_connector("OUT_" + conn)
            state.remove_edge(edge)
    # The sunk node may have been the inner map's only link to the outer one: keep the inner map in its scope
    if not state.edges_between(outer, inner):
        state.add_nedge(outer, inner, Memlet())


def isolate_small_map_axes(
    state: SDFGState, map_entry: nodes.MapEntry, resolver: SymbolResolver | None = None
) -> nodes.MapEntry | None:
    """Move SMALL axes of ``map_entry`` into an inner map, returning remaining entry or ``None``."""
    resolver = resolver or SymbolResolver()
    small = small_map_axes(state, map_entry, resolver)
    if all(small):
        children = {edge.dst for edge in state.out_edges(map_entry)}
        if len(children) != 1:
            return None
        inner = next(iter(children))
        if not isinstance(inner, nodes.MapEntry) or all(small_map_axes(state, inner, resolver)):
            return None
        # Permissive: nested map takes outer schedule; inner range still cannot read outer params.
        if not MapCollapse.can_be_applied_to(
            state.sdfg, outer_map_entry=map_entry, inner_map_entry=inner, permissive=True
        ):
            return None
        map_entry, collapsed = MapCollapse.apply_to(
            state.sdfg, outer_map_entry=map_entry, inner_map_entry=inner, permissive=True, save=False
        )
        small = small_map_axes(state, map_entry, resolver)
    if all(small) or not any(small):
        return None
    outer, extracted_dims = extract_map_dims(
        state.sdfg, map_entry, [dim for dim, is_small in enumerate(small) if not is_small]
    )
    return outer


def isolate_short_reduced_axes(state: SDFGState, map_entry: nodes.MapEntry) -> bool:
    """Move the axes of literal small extent that ``map_entry`` reduces over into an inner sequential map: threads on
    such an axis add a handful of values atomically, one thread sums them in a register. Returns whether it did."""
    updates = [
        {str(free) for free in edge.data.subset.free_symbols}
        for edge in state.in_edges(state.exit_node(map_entry))
        if edge.data.wcr is not None
    ]
    short = [
        size.is_number and symbolic.is_small_extent(size, state.sdfg.facts()) and any(p not in u for u in updates)
        for p, size in zip(map_entry.map.params, map(symbolic.pystr_to_symbolic, map_entry.map.range.size()))
    ]
    kept = [dim for dim, is_short in enumerate(short) if not is_short]
    # A kernel of short axes only keeps its grid: they are all it has to run in parallel
    if not any(short) or all(
        symbolic.is_small_extent(symbolic.pystr_to_symbolic(map_entry.map.range.size()[dim]), state.sdfg.facts())
        for dim in kept
    ):
        return False
    extract_map_dims(state.sdfg, map_entry, kept)
    return True


def order_collapsed_axes(state: SDFGState, kernel: nodes.MapEntry) -> None:
    """Put the grid axes of a collapsed ``kernel`` in stride order: the collapse prepends the outer axis, which may
    walk a smaller stride than the ones it now precedes (``for jk: for (jb, jc): a[jb, jk, jc]``). The last axis
    stays. A block with rows of threads was chosen for its axes, so it keeps the order."""
    block = fixed_block_size(kernel.map)
    if block is not None and any(int(threads) > 1 for threads in block[1:]):
        return
    params = list(kernel.map.params)
    edges = state.scope_subgraph(kernel, include_entry=True, include_exit=True).edges()
    order = min_stride_order(edges, state.sdfg, params)
    if order is not None and order[-1] == len(params) - 1 and not depends_on_order(state, kernel):
        permute_map(kernel, order)


@properties.make_properties
class ContiguousAxisToThreads(ppl.Pass):
    """Collapse ``GPU_Device map k { per-k work; map l }`` into ``GPU_Device map [k, l]`` when ``l``
    indexes the unit-stride dimension, sinking the per-k work into the lanes."""

    CATEGORY: str = "Device Specialization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Scopes | ppl.Modifies.AccessNodes | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def promote(
        self, state: SDFGState, sdfg: SDFG, outer: nodes.MapEntry, collapse: MapCollapse, resolver: SymbolResolver
    ) -> bool:
        children = state.scope_children()[outer]
        inners = [c for c in children if isinstance(c, nodes.MapEntry)]
        if len(inners) != 1 or inners[0].map.schedule not in SERIAL_OR_DEVICE:
            return False
        inner = inners[0]
        # A SMALL unit-stride axis (the offload isolated it for this) stays a loop in each thread, never a thread axis.
        # Earlier SMALL axes of ``inner`` (e.g. a small block count above a wide unit-stride axis) are left out of the
        # collapsed grid afterwards by :func:`isolate_small_map_axes`.
        if statically_narrower_than_warp(inner) or small_map_axes(state, inner, resolver)[-1]:
            return False
        outer_exit, inner_exit = state.exit_node(outer), state.exit_node(inner)
        epilogue = [
            c
            for c in children
            if c not in (inner, inner_exit, outer_exit)
            and forwards_exit(state, c, outer, inner, inner_exit, outer_exit)
        ]
        prologue = [c for c in children if c not in (inner, inner_exit, outer_exit) and c not in epilogue]
        if any(not c.startswith("IN_") for c in inner.in_connectors):
            return False
        if any(OrderedSet(map(str, symbolic.symlist(rng))) & OrderedSet(outer.map.params) for rng in inner.map.range):
            return False
        if unit_stride_param(state, sdfg, outer, inner) != inner.map.params[-1]:
            return False
        if not exits_adjacent(state, outer_exit, inner_exit, prologue, epilogue):
            return False
        ends = (outer, inner, outer_exit)
        plan = sink_plan(state, sdfg, ends, prologue)
        if plan is None:
            return False
        forwarded, sunk = plan
        for node in forwarded:
            rewire_forwarded(state, node, outer, inner)
        # Process sink nodes (out_degree == 0) before forwarding nodes (out_degree == 1) so matching_in on outer_exit
        # is still present before the forwarder is rewired.
        for node in sorted(epilogue, key=lambda n: state.out_degree(n)):
            rewire_forwarded_exit(state, node, inner_exit, outer_exit)
        for node in sunk:
            sink_node(state, node, ends, inner_exit)
        for node in sunk:
            if state.in_degree(node) == 0:
                state.add_edge(inner, None, node, None, Memlet())
            if state.out_degree(node) == 0:
                state.add_edge(node, None, inner_exit, None, Memlet())
        collapse.setup_match(
            sdfg,
            state.parent_graph.cfg_id,
            state.block_id,
            {MapCollapse.outer_map_entry: outer, MapCollapse.inner_map_entry: inner},
            0,
            override=True,
        )
        if not collapse.can_be_applied(state, 0, sdfg, permissive=True):
            raise RuntimeError(f"{outer.map.label}: MapCollapse refused a nest this pass made perfect")
        kernel, _ = collapse.apply(state, sdfg)
        # A SMALL outer axis left the grid for the threads to walk; the collapse brought it back
        kernel = isolate_small_map_axes(state, kernel, resolver) or kernel
        order_collapsed_axes(state, kernel)
        return True

    def apply_pass(self, sdfg: SDFG, _pipeline_results: dict[str, Any]) -> int | None:
        """Collapse every device nest whose inner map walks the unit-stride axis.

        :param sdfg: the offloaded SDFG, in place.
        :param _pipeline_results: unused.
        :returns: how many kernels were collapsed, or ``None`` if none were.
        """
        collapse = MapCollapse()
        resolver = SymbolResolver()
        collapsed = 0
        for sd in sdfg.all_sdfgs_recursive():
            for state in sd.states():
                scope = state.scope_dict()
                kernels = [
                    n
                    for n in state.nodes()
                    if isinstance(n, nodes.MapEntry)
                    and scope[n] is None
                    and n.map.schedule == dtypes.ScheduleType.GPU_Device
                ]
                collapsed += sum(self.promote(state, sd, k, collapse, resolver) for k in kernels)
        return collapsed or None
