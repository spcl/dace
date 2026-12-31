# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fills tables and constants that kernels read on the device."""

from copy import deepcopy

from ordered_set import OrderedSet

from dace import Memlet, data, dtypes
from dace.sdfg import SDFG, nodes
from dace.sdfg.state import SDFGState
from dace.transformation.passes.analysis.loop_analysis import enclosing_loops
from dace.transformation.passes.offloading.host_code import HostCode
from dace.transformation.passes.offloading.offloading_helpers import (
    enclosing_kernel,
    has_GPU_schedule,
    is_length1_array,
    is_scalar,
)
from dace.transformation.passes.offloading.placement import rename_in_state, twin_name
from dace.transformation.passes.offloading.size1_wrappers import convex_pieces, wrap_region_in_size1_map


def initialize_device_tables_on_the_device(host_code: HostCode, sdfg: SDFG) -> None:
    """Fill host-initialized tables with one size-1 kernel per state when a later kernel reads them.

    A table also read on the host keeps its host fill and gets a device twin the kernels read instead. Fills with
    work between them that waits for the first and precedes the second take a kernel on each side of it.
    """
    regions: dict[SDFGState, OrderedSet[nodes.Tasklet]] = {}
    for name, (state, tasklets, twin_states) in device_tables(host_code, sdfg).items():
        order_fills_directly(state, tasklets)
        if twin_states is not None:
            tasklets = fill_device_twin(sdfg, state, tasklets, name, twin_states)
        regions.setdefault(state, OrderedSet()).update(tasklets)
    for state, region in regions.items():
        for piece in convex_pieces(state, region):
            wrap_region_in_size1_map(state, piece)
    if regions:
        host_code.cache_scopes(sdfg)


def device_tables(
    host_code: HostCode, sdfg: SDFG
) -> dict[str, tuple[SDFGState, OrderedSet[nodes.Tasklet], list | None]]:
    """Tables to fill on the device: ``name -> (fill state, fill tasklets, device-side states or None)``.

    Requires a transient array read by a kernel, written only by single-output scalar-input tasklets in
    one top-level state, and never written by a kernel (host and device copies must agree). ``None`` means
    move the fill; otherwise lists host-only states reading the twin. Tables read both ways stay untouched.
    """
    host_read: OrderedSet[str] = OrderedSet(
        name for edge in sdfg.all_interstate_edges() for name in edge.data.used_arrays(sdfg.arrays)
    )
    for region in sdfg.all_control_flow_regions():
        host_read |= OrderedSet(memlet.data for memlet in region.get_meta_read_memlets() if memlet.data is not None)
    refused: OrderedSet[str] = OrderedSet()
    fills: dict[str, dict[SDFGState, OrderedSet[nodes.Tasklet]]] = {}
    #: Per table and state, the sides touching it there: True for device code, False for host code.
    sides: dict[str, dict[SDFGState, set[bool]]] = {}
    for state in sdfg.states():
        scopes = host_code.scopes[state]
        looped = bool(enclosing_loops(state))
        for node in state.data_nodes():
            desc = sdfg.arrays.get(node.data)
            if type(desc) is not data.Array or not desc.transient or is_length1_array(node.data, sdfg):
                continue
            touched = sides.setdefault(node.data, {}).setdefault(state, set())
            if enclosing_kernel(scopes, node):
                touched.add(True)
                if any(
                    not isinstance(edge.src, nodes.EntryNode) and not edge.data.is_empty()
                    for edge in state.in_edges(node)
                ):
                    refused.add(node.data)
                continue
            for edge in state.out_edges(node):
                if isinstance(edge.dst, nodes.MapEntry) and has_GPU_schedule(edge.dst):
                    touched.add(True)
                elif not edge.data.is_empty():
                    touched.add(False)
                    host_read.add(node.data)
            for edge in state.in_edges(node):
                if edge.data.is_empty():
                    continue
                if (
                    not looped
                    and edge.src not in host_code.callbacks
                    and fills_from_scalars(sdfg, state, scopes, edge.src)
                ):
                    fills.setdefault(node.data, {}).setdefault(state, OrderedSet()).add(edge.src)
                    touched.add(False)
                else:
                    refused.add(node.data)
    tables: dict[str, tuple[SDFGState, OrderedSet[nodes.Tasklet], list[SDFGState] | None]] = {}
    for name, per_state in fills.items():
        if name in refused or len(per_state) != 1 or not any(True in on for on in sides[name].values()):
            continue
        ((state, tasklets),) = per_state.items()
        if name not in host_read:
            tables[name] = (state, tasklets, None)
        elif all(len(on) < 2 for on in sides[name].values()):
            tables[name] = (state, tasklets, [other for other, on in sides[name].items() if True in on])
    return tables


def order_fills_directly(state: SDFGState, tasklets: OrderedSet[nodes.Tasklet]) -> None:
    """Move each ordering edge ``write node -> fill`` between two fills of a table onto what the write node waits
    for: the node stays outside the kernel of the fills, and a path through it would leave and re-enter it."""
    written = OrderedSet(e.dst for tasklet in tasklets for e in state.out_edges(tasklet) if not e.data.is_empty())
    for node in written:
        for order in state.out_edges(node):
            if order.data.is_empty() and order.dst in tasklets:
                for before in OrderedSet(e.src for e in state.in_edges(node)):
                    state.add_nedge(before, order.dst, Memlet())
                state.remove_edge(order)


def fill_device_twin(
    sdfg: SDFG, state: SDFGState, tasklets: OrderedSet[nodes.Tasklet], name: str, twin_states: list
) -> OrderedSet[nodes.Tasklet]:
    """Clone the fill of ``name`` onto a device twin, point ``twin_states`` at it, return the clones;
    the twin takes the copy analysis's device name."""
    twin = twin_name(name, "gpu")
    desc = deepcopy(sdfg.arrays[name])
    desc.storage = dtypes.StorageType.GPU_Global
    sdfg.add_datadesc(twin, desc)
    for other in twin_states:
        rename_in_state(other, {name: twin})
    target = state.add_access(twin)
    clones: dict[nodes.Node, nodes.Tasklet] = {tasklet: deepcopy(tasklet) for tasklet in tasklets}
    for tasklet, clone in clones.items():
        state.add_node(clone)
        for edge in state.in_edges(tasklet):
            source = clones.get(edge.src, edge.src)
            state.add_edge(source, edge.src_conn, clone, edge.dst_conn, deepcopy(edge.data))
        (write,) = (edge for edge in state.out_edges(tasklet) if not edge.data.is_empty())
        memlet = deepcopy(write.data)
        memlet.data = twin
        state.add_edge(clone, write.src_conn, target, None, memlet)
    return OrderedSet(clones.values())


def fills_from_scalars(sdfg: SDFG, state: SDFGState, scopes: dict, node: nodes.Node) -> bool:
    """A top-level tasklet with one output whose every input is a scalar, or that has none."""
    return (
        isinstance(node, nodes.Tasklet)
        and scopes[node] is None
        and state.out_degree(node) == 1
        and all(
            edge.data.is_empty() or (isinstance(edge.src, nodes.AccessNode) and is_scalar(edge.src.data, sdfg))
            for edge in state.in_edges(node)
        )
    )


def fill_device_constants(sdfg: SDFG) -> None:
    """Give a ``GPU_Global`` constant a host twin and fill its device copy at entry.

    Code generation emits the constant as a host ``constexpr`` and never allocates it; the device copy is
    allocated for the whole run so the entry fill reaches every kernel.
    """
    for name in list(sdfg.constants_prop):
        desc = sdfg.arrays.get(name)
        if type(desc) is not data.Array or desc.storage != dtypes.StorageType.GPU_Global:
            continue
        value = sdfg.constants_prop.pop(name)[1]
        host_desc = deepcopy(desc)
        host_desc.storage = dtypes.StorageType.Default
        host_desc.transient = True
        host_name = sdfg.add_datadesc(f"{name}_host", host_desc, find_new_name=True)
        sdfg.add_constant(host_name, value, host_desc)
        desc.transient = True
        desc.lifetime = dtypes.AllocationLifetime.SDFG
        fill = sdfg.add_state_before(sdfg.start_block, f"fill_{name}", is_start_block=True)
        fill.add_nedge(fill.add_read(host_name), fill.add_write(name), Memlet.from_array(host_name, host_desc))
