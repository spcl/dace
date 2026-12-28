# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Twins: a container used on the side it does not live on is accessed and copied through a twin on that side."""

from typing import NamedTuple

from ordered_set import OrderedSet

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import Memlet, data, dtypes, subsets
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import ControlFlowBlock, ControlFlowRegion


def rename_interstate_reads(sdfg: SDFG, edges: list[MultiConnectorEdge]) -> None:
    """Renames the device-resident containers ``edges`` read to their host twins."""
    for edge in edges:
        for name in edge.data.used_arrays(sdfg.arrays):
            if helpers.is_array(name, sdfg) and helpers.is_array_stored_on_GPU(sdfg, name):
                edge.data.replace(name, helpers.twin_name(name, False))


def rename_header_reads(sdfg: SDFG, block: ControlFlowBlock, names: OrderedSet[str]) -> None:
    """Renames the device-resident ``names`` a loop or branch header reads to their host twins."""
    block.replace_meta_accesses(
        {name: helpers.twin_name(name, False) for name in names if helpers.is_array_stored_on_GPU(sdfg, name)}
    )


def rename_in_state(sdfg: SDFG, state: SDFGState, where: dict[str, bool]) -> None:
    """Point ``state``'s accesses at the twin of every container that is on the side it does not live on, and those of its
    views at a view of the twin."""
    names = OrderedSet(node.data for node in state.data_nodes())
    names |= OrderedSet(edge.data.data for edge in state.edges() if not edge.data.is_empty())
    away = {
        name: where[name]
        for name in names
        if name in where and helpers.is_array_stored_on_GPU(sdfg, name) != where[name]
    }
    for access in state.data_nodes():
        if isinstance(access.desc(sdfg), data.View):
            origin = sdutil.get_last_view_node(state, access)
            if origin is not None and origin.data in away:
                away[access.data] = away[origin.data]
    rename = {name: twin(sdfg, name, on_gpu) for name, on_gpu in away.items()}
    for access in state.data_nodes():
        access.data = rename.get(access.data, access.data)
    for edge in state.edges():
        if not edge.data.is_empty():
            edge.data.data = rename.get(edge.data.data, edge.data.data)


def twin(sdfg: SDFG, name: str, on_gpu: bool) -> str:
    """The copy of ``name`` on one side, declared if it is new."""
    copy = helpers.twin_name(name, on_gpu)
    if copy not in sdfg.arrays:
        desc = sdfg.arrays[name].clone()
        desc.storage = dtypes.StorageType.GPU_Global if on_gpu else dtypes.StorageType.Default
        desc.transient = True
        sdfg.add_datadesc(copy, desc)
    return copy


def place_views(sdfg: SDFG) -> None:
    """Stores a view where the container it aliases lives, or in a register inside a kernel."""
    for state in sdfg.states():
        scopes = state.scope_dict()
        for node in state.data_nodes():
            desc = sdfg.arrays[node.data]
            if not isinstance(desc, data.View):
                continue
            parent = scopes[node]
            if isinstance(parent, nodes.MapEntry) and parent.schedule in dtypes.GPU_SCHEDULES:
                desc.storage = dtypes.StorageType.Register
                continue
            origin = sdutil.get_last_view_node(state, node)
            if origin is not None:
                desc.storage = sdfg.arrays[origin.data].storage


class Copy(NamedTuple):
    """Copy ``names`` to the device or back, in a new state before or after ``block`` of ``region``."""

    region: ControlFlowRegion
    block: ControlFlowBlock
    before: bool
    names: OrderedSet[str]
    to_gpu: bool


def insert_copy_state(sdfg: SDFG, copy: Copy) -> None:
    label = f"copy_{'_'.join(sorted(copy.names))}_{'to_gpu' if copy.to_gpu else 'to_host'}"
    if copy.before:
        state = copy.region.add_state_before(copy.block, label, is_start_block=copy.block is copy.region.start_block)
    else:
        state = copy.region.add_state_after(copy.block, label)
    for name in copy.names:
        at_home = helpers.is_array_stored_on_GPU(sdfg, name)
        src, dst = name, twin(sdfg, name, not at_home)
        if at_home == copy.to_gpu:
            src, dst = dst, src
        whole = [subsets.Range.from_array(sdfg.arrays[side]) for side in (src, dst)]
        state.add_nedge(
            state.add_access(src), state.add_access(dst), Memlet(data=src, subset=whole[0], other_subset=whole[1])
        )


def insert_copies(sdfg: SDFG, copies: list[Copy]) -> None:
    """Turns the planned copies into states, after every access is renamed.

    Drops a copy toward a container's home when nothing writes its twin. Fills the twin of a container neither side
    writes once, at the SDFG's entry, unless it is optional: a branch may guard it.
    """
    written = OrderedSet(
        node.data for state in sdfg.states() for node in state.data_nodes() if helpers.is_written(state, node)
    )
    fills: dict[bool, OrderedSet[str]] = {True: OrderedSet(), False: OrderedSet()}
    for copy in copies:
        needed: OrderedSet[str] = OrderedSet()
        for name in copy.names:
            at_home = helpers.is_array_stored_on_GPU(sdfg, name)
            twin_written = helpers.twin_name(name, not at_home) in written
            if name not in written and not twin_written and not sdfg.arrays[name].optional:
                if at_home != copy.to_gpu:
                    fills[copy.to_gpu].add(name)
            elif at_home != copy.to_gpu or twin_written:
                needed.add(name)
        if needed:
            insert_copy_state(sdfg, copy._replace(names=needed))
    for to_gpu, names in fills.items():
        if names:
            insert_copy_state(sdfg, Copy(sdfg, sdfg.start_block, True, names, to_gpu))
