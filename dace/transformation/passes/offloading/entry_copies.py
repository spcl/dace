# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Host code reads some device arguments from a copy made at the entry of the SDFG."""

import dataclasses
from collections.abc import Set as AbstractSet

from ordered_set import OrderedSet

from dace import data, dtypes, symbolic
from dace.sdfg import SDFG, nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import LoopRegion, SDFGState
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.offloading.device_data import data_sides
from dace.transformation.passes.offloading.host_code import HostCode
from dace.transformation.passes.offloading.host_scalars import is_device_value
from dace.transformation.passes.offloading.offloading_helpers import enclosing_kernel
from dace.transformation.passes.offloading.paths import runs_in_every_version, runs_on_every_path
from dace.transformation.passes.offloading.placement import declare_twin


@dataclasses.dataclass
class EntryCopies:
    """The copies of device arguments that host code reads, made at the entry of an SDFG."""

    #: Arguments that host code reads from such a copy
    arguments: OrderedSet[str] = dataclasses.field(default_factory=OrderedSet)
    #: Copies that element loads name directly: they stay on the host in every state
    named: OrderedSet[str] = dataclasses.field(default_factory=OrderedSet)
    #: The state at the entry that loads those elements: the other copies join it
    state: SDFGState | None = None


def read_arguments_from_host_copies(host_code: HostCode, sdfg: SDFG) -> EntryCopies:
    """Choose the device arguments that host code reads from a copy made at entry: those no kernel touches, and those
    nothing writes. Host work on them stays on the host. Element loads (:func:`entry_loads`) read that copy too, or
    run once at entry."""
    host, device, written = data_sides(host_code, sdfg)
    # The level's own interstate edges run every time: what they index is host use as well
    host |= OrderedSet(name for edge in sdfg.edges() for name in edge.data.used_arrays(sdfg.arrays))
    candidates = OrderedSet(
        name
        for name, desc in sdfg.arrays.items()
        if desc.storage == dtypes.StorageType.GPU_Global
        and not (desc.transient or isinstance(desc, data.Stream))
        and not (name in device and name in written)
    )
    loads = {name: edges for name, edges in entry_loads(sdfg, written).items() if name in candidates}
    # Loads that each run exactly once transfer their own elements: a whole-container copy would move more
    once = OrderedSet(
        name
        for name, edges in loads.items()
        if name not in host and not any(load_shares_a_copy(state, edge) for state, edge in edges)
    )
    copies = EntryCopies((host & candidates) | (OrderedSet(loads) - once))
    if not loads:
        return copies
    copies.state = sdfg.add_state_before(sdfg.start_block, "copy_element_loads", is_start_block=True)
    for name, edges in loads.items():
        source = name if name in once else declare_twin(sdfg, name)
        if source != name:
            copies.named.add(source)
        for state, edge in edges:
            load_from_host(sdfg, copies.state, state, edge, source)
    # The entry state is a new block, so later steps use the refreshed scope cache.
    host_code.cache_scopes(sdfg)
    return copies


def entry_loads(sdfg: SDFG, written: AbstractSet[str]) -> dict[str, list[tuple[SDFGState, MultiConnectorEdge]]]:
    """``{argument: outermost edges}`` of the host loads of single elements that can read a copy made at entry.

    A kernel reads the argument itself, so a load inside one is not among them. The argument is one no code
    writes, the element's index depends on arguments and constants only, and the argument is read on every run:
    one that only a branch or a loop reads may be absent (an optional argument, a pointer guarded by
    ``is_associated``) and is loaded where it is. The two versions of a specialized loop are no such branch.
    """
    arguments = {str(symbol) for symbol in sdfg.free_symbols} - loop_analysis.assigned_symbols(sdfg)
    found: dict[str, list[tuple[SDFGState, MultiConnectorEdge]]] = {}
    unconditional: OrderedSet[str] = OrderedSet()
    for state in sdfg.states():
        scopes = state.scope_dict()
        for node in state.data_nodes():
            name = node.data
            desc = sdfg.arrays[name]
            if desc.transient or state.in_degree(node) > 0 or name in written or desc.optional:
                continue
            for edge in state.out_edges(node):
                # Every use the edge fans out to must be such a load, or it would move a kernel's read
                leaves = state.memlet_tree(edge).leaves()
                if any(enclosing_kernel(scopes, leaf.dst) is not None for leaf in leaves):
                    continue
                loads = [loads_element(state, state.memlet_path(leaf), arguments) for leaf in leaves]
                if None not in loads:
                    found.setdefault(name, []).append((state, edge))
                    if runs_in_every_version(state) and any(loads):
                        unconditional.add(name)
    return {name: edges for name, edges in found.items() if name in unconditional}


def load_shares_a_copy(state: SDFGState, edge: MultiConnectorEdge) -> bool:
    """Whether a load behind ``edge`` can run more than once (loop, map, nested SDFG) or sits under a guard, so
    a copy made at entry serves it."""
    region = state.parent_graph
    while not isinstance(region, SDFG):
        if isinstance(region, LoopRegion):
            return True
        region = region.parent_graph
    scopes = state.scope_dict()
    return not runs_on_every_path(state) or any(
        scopes[leaf.dst] is not None or isinstance(leaf.dst, nodes.NestedSDFG)
        for leaf in state.memlet_tree(edge).leaves()
    )


def loads_element(state: SDFGState, path: list[MultiConnectorEdge], arguments: AbstractSet[str]) -> bool | None:
    """Whether ``path`` copies one element, indexed by ``arguments``, into a host scalar: directly, or inside
    a nested SDFG that does nothing else with what it is handed. ``None`` if it does anything else, else
    whether a load runs whenever ``state.sdfg`` does.
    """
    sdfg, source, target = state.sdfg, path[0].src, path[-1].dst
    # The memlet may name the scalar (``a[0] <- table[i]``), so its own subset need not be the element read
    subset = path[-1].data.get_src_subset(path[-1], state)
    if subset is None or not {str(symbol) for symbol in subset.free_symbols} <= arguments:
        return None
    if isinstance(target, nodes.AccessNode):
        desc = sdfg.arrays[target.data]
        element = sdfg.arrays[source.data].total_size != 1 and desc.transient and desc.total_size == 1
        # A value only device code takes is copied on the device: it is no reason to copy the argument to the host
        element = element and not is_device_value(sdfg, target.data)
        return runs_on_every_path(state) if element and subset.num_elements() == 1 else None
    if not isinstance(target, nodes.NestedSDFG) or path[-1].dst_conn in target.out_connectors:
        return None
    body, name = target.sdfg, path[-1].dst_conn
    inner = [
        (body_state, body_state.memlet_path(edge))
        for body_state in body.states()
        for node in body_state.data_nodes()
        if node.data == name
        for edge in body_state.out_edges(node)
    ]
    if any(name in edge.data.free_symbols for edge in body.all_interstate_edges()):
        return None
    # The body's symbols are what the binding maps to the arguments of this level
    bound = {
        str(symbol)
        for symbol, value in target.symbol_mapping.items()
        if {str(free) for free in symbolic.pystr_to_symbolic(value).free_symbols} <= arguments
    } - loop_analysis.assigned_symbols(body)
    loads = [loads_element(body_state, inner_path, bound) for body_state, inner_path in inner]
    if not loads or None in loads:
        return None
    return runs_in_every_version(state) and any(loads)


def load_from_host(sdfg: SDFG, entry: SDFGState, state: SDFGState, edge: MultiConnectorEdge, host_name: str) -> None:
    """Point the element loads behind ``edge`` (:func:`entry_loads`) at ``host_name`` (the argument itself for one
    that gets no host copy), and move a load into a scalar nothing else writes to ``entry``. A guarded load stays
    where it is: the element it reads need not exist when its guard fails."""
    tree = state.memlet_tree(edge)
    nested = [path_edge for path_edge in tree if isinstance(path_edge.dst, nodes.NestedSDFG)]
    source, target = edge.src, edge.dst
    if source.data != host_name:
        for path_edge in tree:
            if path_edge.data.data == source.data:
                path_edge.data.data = host_name
        state.remove_edge(edge)
        source_name, source = source, state.add_access(host_name)
        edge = state.add_edge(source, None, target, edge.dst_conn, edge.data)
        if state.degree(source_name) == 0:
            state.remove_node(source_name)
    for path_edge in nested:
        path_edge.dst.sdfg.arrays[path_edge.dst_conn].storage = sdfg.arrays[host_name].storage
    if not isinstance(target, nodes.AccessNode) or state is entry or not runs_on_every_path(state):
        return
    writers = [s for s in sdfg.states() for n in s.data_nodes() if n.data == target.data and s.in_degree(n)]
    if len(writers) != 1 or state.in_degree(target) != 1:
        return
    copies = [node for node in entry.data_nodes() if node.data == host_name]
    copied = copies[0] if copies else entry.add_access(host_name)
    entry.add_edge(copied, None, entry.add_access(target.data), None, edge.data)
    state.remove_edge(edge)
    for node in (source, target):
        if state.degree(node) == 0:
            state.remove_node(node)
