# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Twins: a container used on the side it does not live on is accessed and copied through a twin on that side."""

from collections.abc import Iterable
from typing import NamedTuple

from ordered_set import OrderedSet

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import Memlet, data, dtypes, subsets
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.state import ControlFlowBlock, ControlFlowRegion


class Copy(NamedTuple):
    """Copy ``names`` to the device or back, in a new state before or after ``block`` of ``region``."""

    region: ControlFlowRegion
    block: ControlFlowBlock
    before: bool
    names: OrderedSet[str]
    to_gpu: bool


class Twins:
    """The twins of the containers of ``sdfg``, declared when the first use asks for one."""

    def __init__(self, sdfg: SDFG) -> None:
        self.sdfg = sdfg
        self.names: dict[str, str] = {}
        #: The views that control flow outside the states reads, and the containers behind each.
        self.viewed_by_control_flow: dict[str, OrderedSet[str]] = {}
        reads: OrderedSet[str] = OrderedSet()
        for region in sdfg.all_control_flow_regions():
            reads |= helpers.interstate_reads(sdfg, region.edges()) | helpers.header_reads(sdfg, region)
        for state in sdfg.states():
            for node in state.data_nodes():
                origin = sdutil.get_last_view_node(state, node)
                if node.data in reads and origin is not None and origin is not node:
                    self.viewed_by_control_flow.setdefault(node.data, OrderedSet()).add(origin.data)

    def of(self, name: str) -> str:
        """The copy of ``name`` on the side it does not live on."""
        if name not in self.names:
            on_gpu = not helpers.is_array_stored_on_GPU(self.sdfg, name)
            desc = self.sdfg.arrays[name].clone()
            desc.storage = dtypes.StorageType.GPU_Global if on_gpu else dtypes.StorageType.Default
            desc.transient = True
            if desc.lifetime == dtypes.AllocationLifetime.External:  # the caller provides memory for the original only
                desc.lifetime = dtypes.AllocationLifetime.SDFG
            self.names[name] = self.sdfg.add_datadesc(f"{'gpu' if on_gpu else 'host'}_{name}", desc, find_new_name=True)
        return self.names[name]

    def host_names(self, names: Iterable[str]) -> dict[str, str]:
        """What host code reads in place of those of ``names`` that live on the device."""
        return {name: self.of(name) for name in names if helpers.is_array_stored_on_GPU(self.sdfg, name)}

    def rename_in_state(self, state: SDFGState, where: dict[str, bool]) -> None:
        """Point ``state``'s accesses at the twin of every container that is on the side it does not live on, and those
        of its views at a view of the twin."""
        names = OrderedSet(node.data for node in state.data_nodes())
        names |= OrderedSet(edge.data.data for edge in state.edges() if not edge.data.is_empty())
        away = OrderedSet(
            name for name in names if name in where and helpers.is_array_stored_on_GPU(self.sdfg, name) != where[name]
        )
        away = helpers.with_views(state, away)
        if refused := away & self.viewed_by_control_flow.keys():
            raise NotImplementedError(
                f"control flow reads the view {refused[0]!r} of device data, which its state alone can access: "
                "copy the value to a scalar"
            )
        rename = {name: self.of(name) for name in away}
        for access in state.data_nodes():
            access.data = rename.get(access.data, access.data)
        for edge in state.edges():
            if not edge.data.is_empty():
                edge.data.data = rename.get(edge.data.data, edge.data.data)

    def insert_copy_state(self, copy: Copy) -> None:
        label = f"copy_{'_'.join(sorted(copy.names))}_{'to_gpu' if copy.to_gpu else 'to_host'}"
        if copy.before:
            start = copy.block is copy.region.start_block
            state = copy.region.add_state_before(copy.block, label, is_start_block=start)
        else:
            state = copy.region.add_state_after(copy.block, label)
        for name in copy.names:
            src, dst = name, self.of(name)
            if helpers.is_array_stored_on_GPU(self.sdfg, name) == copy.to_gpu:
                src, dst = dst, src
            whole = [subsets.Range.from_array(self.sdfg.arrays[side]) for side in (src, dst)]
            memlet = Memlet(data=src, subset=whole[0], other_subset=whole[1])
            state.add_nedge(state.add_access(src), state.add_access(dst), memlet)

    def insert_copies(self, copies: list[Copy]) -> None:
        """Turns the planned copies into states, after every access is renamed.

        Drops a copy toward a container's home when nothing writes its twin. Fills the twin of a container neither side
        writes once, at the SDFG's entry, unless it is optional: a branch may guard it.
        """
        written = OrderedSet(
            node.data for state in self.sdfg.states() for node in state.data_nodes() if node.has_writes(state)
        )
        fills: dict[bool, OrderedSet[str]] = {True: OrderedSet(), False: OrderedSet()}
        for copy in copies:
            needed: OrderedSet[str] = OrderedSet()
            for name in copy.names:
                away = helpers.is_array_stored_on_GPU(self.sdfg, name) != copy.to_gpu
                twin_written = self.names.get(name) in written
                if name not in written and not twin_written and not self.sdfg.arrays[name].optional:
                    if away:
                        fills[copy.to_gpu].add(name)
                elif away or twin_written:
                    needed.add(name)
            if needed:
                self.insert_copy_state(copy._replace(names=needed))
        for to_gpu, names in fills.items():
            if names:
                self.insert_copy_state(Copy(self.sdfg, self.sdfg.start_block, True, names, to_gpu))


def place_views_and_streams(sdfg: SDFG) -> None:
    """Stores a view where the container it aliases lives, or in a register directly in the scope of a kernel, and a
    transient stream that a kernel uses on the device. A view of containers on both sides becomes two."""
    placed: dict[str, dtypes.StorageType] = {}
    stream_in_kernels: dict[str, bool] = {}
    for state in sdfg.states():
        scopes = state.scope_dict()
        for node in state.data_nodes():
            desc = sdfg.arrays[node.data]
            if isinstance(desc, data.Stream) and desc.transient:
                for end in [end for edge in state.all_edges(node) for end in (edge.src, edge.dst)]:
                    if isinstance(end, nodes.AccessNode):
                        continue
                    if stream_in_kernels.setdefault(node.data, helpers.is_kernel(end)) != helpers.is_kernel(end):
                        raise NotImplementedError(
                            f"kernels and host code both use the stream {node.data!r}: use an array"
                        )
                if stream_in_kernels.get(node.data):
                    desc.storage = dtypes.StorageType.GPU_Global
            if not isinstance(desc, data.View):
                continue
            parent = scopes[node]
            origin = sdutil.get_last_view_node(state, node)
            if parent is not None and helpers.is_kernel(parent):
                storage = dtypes.StorageType.Register
            elif origin is not None:
                storage = sdfg.arrays[origin.data].storage
            else:
                continue
            if placed.setdefault(node.data, storage) != storage:
                name = sdfg.add_datadesc(node.data, desc.clone(), find_new_name=True)
                state.replace(node.data, name)
                placed[name] = storage
            sdfg.arrays[node.data].storage = storage
