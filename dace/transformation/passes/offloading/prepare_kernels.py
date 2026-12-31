# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Gives kernels their shape before anything is placed: axes, guards, serial loops and launch ranges."""

from ordered_set import OrderedSet

from dace import data, symbolic
from dace.sdfg import SDFG, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import SubgraphView
from dace.sdfg.state import (
    BreakBlock,
    ConditionalBlock,
    ContinueBlock,
    LoopRegion,
    ReturnBlock,
    SDFGState,
    SymbolResolver,
    is_written,
)
from dace.transformation.helpers import nest_sdfg_subgraph
from dace.transformation.interstate.map_loop_interchange import isolate_map
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.canonicalize.guards import hoist_map_invariant_guards
from dace.transformation.passes.cpu_specialization.decide_cpu_parallel_axes import data_derived, short_loop
from dace.transformation.passes.gpu_specialization.contiguous_axis_to_threads import (
    isolate_short_reduced_axes,
    isolate_small_map_axes,
)
from dace.transformation.passes.offloading.device_data import data_written_by_device_code
from dace.transformation.passes.offloading.host_code import HostCode
from dace.transformation.passes.offloading.offloading_helpers import is_array
from dace.transformation.passes.offloading.size1_wrappers import wrap_region_in_size1_map
from dace.transformation.passes.offloading.taskloop import is_device_work


def isolate_small_kernel_axes(host_code: HostCode, sdfg: SDFG) -> bool:
    """Move ``SMALL`` axes of each kernel, and short axes it reduces over, off its grid into a nested sequential map.

    Keeps larger axes as grid in original order; a kernel over only ``SMALL`` axes collapses to its
    larger-axis map if possible. Returns whether any map changed.
    """
    # The root's too: a bound reaches a nested SDFG offloaded on its own through its symbol mapping.
    root = sdfg
    while root.parent_sdfg is not None:
        root = root.parent_sdfg
    small = any(symbolic.small_bounds(sd.symbol_repo.relations) for sd in root.all_sdfgs_recursive())
    resolver = SymbolResolver()
    changed = False
    for state, entry in host_code.kernel_maps(sdfg):
        if small and isolate_small_map_axes(state, entry, resolver) is not None:
            changed = True
        else:
            changed |= isolate_short_reduced_axes(state, entry)
    return changed


def hoist_kernel_guards(host_code: HostCode, sdfg: SDFG) -> bool:
    """Hoist a kernel-wide guard testing only symbols the kernel does not vary onto the host.

    :returns: whether the SDFG changed.
    """
    changed = False
    tried: OrderedSet[nodes.MapEntry] = OrderedSet()
    while True:
        for state, entry in host_code.kernel_maps(sdfg):
            if entry in tried:
                continue
            tried.add(entry)
            inside = [node for node in host_code.scope_children[state][entry] if not isinstance(node, nodes.MapExit)]
            if len(inside) != 1 or not isinstance(inside[0], nodes.NestedSDFG):
                continue
            body = inside[0].sdfg
            guards = [block for block in body.nodes() if isinstance(block, ConditionalBlock)]
            # A guard reading data would have the host read device data
            if not guards or any(
                condition.get_free_symbols() & body.arrays.keys()
                for block in guards
                for condition, branch in block.branches
                if condition is not None
            ):
                continue
            # 0 is a state split that moved no guard: the cached scopes are stale all the same
            if hoist_map_invariant_guards(state.sdfg, target=entry) is not None:
                changed = True
                host_code.cache_scopes(sdfg)
                break
        else:
            return changed


def lift_serial_loops_beside_kernels(host_code: HostCode, sdfg: SDFG) -> bool:
    """Run a short map-free loop beside kernels as one size-1 kernel.

    Wrapping it reads arrays where neighbouring kernels leave them instead of copying at each loop boundary;
    long loops stay host code (:func:`serial_loop_beside_kernels`). Returns whether any loop was wrapped.
    """
    lifted = False
    for loop in list(sdfg.all_control_flow_regions()):
        if not isinstance(loop, LoopRegion) or loop.sdfg is not sdfg or not serial_loop_beside_kernels(host_code, loop):
            continue
        state = nest_sdfg_subgraph(sdfg, SubgraphView(loop.parent_graph, [loop]))
        body = OrderedSet(node for node in state.nodes() if isinstance(node, nodes.NestedSDFG))
        wrap_region_in_size1_map(state, body)
        lifted = True
    return lifted


def serial_loop_beside_kernels(host_code: HostCode, loop: LoopRegion) -> bool:
    """Whether ``loop`` is map/library/nested-SDFG/callback/view/jump-free, touches an array, sits inside device work,
    and either sweeps an array slice or its whole nest has few trips (:func:`few_trips`).

    A view stays out because the ``views`` edge would be cut by the nested SDFG's connector; loops inside a
    host-only loop stay host code.
    """
    body = list(loop.all_nodes_recursive())
    if any(
        isinstance(node, (nodes.MapEntry, nodes.LibraryNode, nodes.NestedSDFG)) or node in host_code.callbacks
        for node, parent in body
    ):
        return False
    if any(
        isinstance(node, nodes.AccessNode) and isinstance(loop.sdfg.arrays[node.data], data.View)
        for node, parent in body
    ):
        return False
    if any(isinstance(block, (BreakBlock, ContinueBlock, ReturnBlock)) for block in loop.all_control_flow_blocks()):
        return False
    if not any(isinstance(node, nodes.AccessNode) and is_array(node.data, loop.sdfg) for node, parent in body):
        return False
    outer = loop.parent_graph
    while not isinstance(outer, (LoopRegion, SDFG)):
        outer = outer.parent_graph
    if not isinstance(outer, LoopRegion) or not any(
        is_device_work(node) for node, parent in outer.all_nodes_recursive()
    ):
        return False
    # Cost rule: one thread for a short nest or direct array-slice sweep (copies move the whole array);
    # other long nests and long gathers/scatters stay on the host.
    levels = [region for region in loop.all_control_flow_regions(recursive=True) if isinstance(region, LoopRegion)]
    gathers = any(
        data_derived(loop.sdfg, set(map(str, symbolic.free_symbols_and_functions(value) | symbolic.arrays(value))))
        for edge in loop.all_interstate_edges()
        for value in map(symbolic.pystr_to_symbolic, edge.data.assignments.values())
    )
    if not gathers and any(
        isinstance(node, nodes.AccessNode) and len(loop.sdfg.arrays[node.data].shape) > len(levels)
        for node, parent in body
    ):
        return True
    facts = SymbolResolver().facts_at(loop)
    return all(few_trips(region, facts) for region in levels)


def read_launch_ranges_on_host(host_code: HostCode, sdfg: SDFG) -> bool:
    """Hoist host-launched kernel range connectors read from data into interstate reads, as a symbol.

    A kernel under a host map keeps its connector since its range may name outer iterators. A host map gives up its
    connector only if device code writes the range.
    :returns: whether any range was hoisted.
    """
    hoisted = False
    on_device = data_written_by_device_code(sdfg)
    host_launchers = [
        (state, node)
        for state in sdfg.states()
        for node in host_code.scope_children[state][None]
        if (node in host_code.host_maps or node in host_code.taskloops)
        and any(edge.data.data in on_device for edge in sdutil.dynamic_map_inputs(state, node))
    ]
    for state, entry in [*host_code.kernel_maps(sdfg), *host_launchers]:
        if host_code.scopes[state][entry] is not None:
            continue
        owner = state.sdfg
        # The split for an earlier kernel can have moved this one
        state = next(block for block in owner.states() if entry in block.nodes())
        for connector in [edge.dst_conn for edge in sdutil.dynamic_map_inputs(state, entry)]:
            # The split below moves the map into a state of its own
            state = next(block for block in owner.states() if entry in block.nodes())
            edge = next(edge for edge in state.in_edges(entry) if edge.dst_conn == connector)
            name = edge.data.data
            desc = owner.arrays[name]
            if isinstance(desc, data.Stream) or edge.data.subset.num_elements() != 1:
                continue
            if written_before(state, entry, name):
                # What writes the data before the kernel runs in a state before the read
                state = isolate_map(state, entry)
                edge = next(edge for edge in state.in_edges(entry) if edge.dst_conn == connector)
                if written_before(state, entry, name):
                    continue
            if not isinstance(edge.src, nodes.AccessNode):
                continue
            symbol = owner.find_new_symbol(connector)
            owner.add_symbol(symbol, desc.dtype)
            state.remove_edge(edge)
            entry.remove_in_connector(connector)
            if state.degree(edge.src) == 0:
                state.remove_node(edge.src)
            if symbol != connector:
                state.scope_subgraph(entry).replace(connector, symbol)
            read = name if isinstance(desc, data.Scalar) else f"{name}[{edge.data.subset}]"
            region = state.parent_graph
            region.add_state_before(
                state, f"range_{symbol}", is_start_block=region.start_block is state, assignments={symbol: read}
            )
            hoisted = True
    return hoisted


def written_before(state: SDFGState, entry: nodes.MapEntry, name: str) -> bool:
    """Whether ``state`` writes ``name`` upstream of ``entry``."""
    upstream = sdutil.find_upstream_nodes(node_to_start=entry, state=state, seen=set())
    return any(
        isinstance(node, nodes.AccessNode) and node.data == name and is_written(state, node) for node in upstream
    )


def few_trips(loop: LoopRegion, facts: symbolic.Facts) -> bool:
    """Whether ``loop`` runs few trips: a ``SMALL`` or short literal count (:func:`short_loop`), or a segment both
    of whose ends are read from data (a CSR row ``indptr[j]:indptr[j + 1]``)."""
    if short_loop(loop, facts):
        return True
    ends = (loop_analysis.get_init_assignment(loop), loop_analysis.get_loop_end(loop))
    names = [{str(s) for s in symbolic.free_symbols_and_functions(end)} for end in ends if end is not None]
    return len(names) == 2 and all(names) and all(data_derived(loop.sdfg, used) for used in names)
