# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Twins: a container used on the side it does not live on is accessed and copied through a twin on that side."""

from collections.abc import Iterable
from typing import NamedTuple

from ordered_set import OrderedSet

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import Memlet, data, dtypes, subsets
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import Edge
from dace.sdfg.state import ControlFlowBlock, ControlFlowRegion


class Copy(NamedTuple):
    """Copy ``names`` to the device or back, in a new state before or after ``block`` of ``region``."""

    region: ControlFlowRegion
    block: ControlFlowBlock
    before: bool
    names: OrderedSet[str]
    to_gpu: bool


class Twins:
    """The twins of the containers of ``sdfg``, declared when the first use asks for one.

    :param overlapping: arguments of a nested SDFG that are overlapping parts of one container.
    """

    def __init__(self, sdfg: SDFG, overlapping: OrderedSet[str]) -> None:
        self.sdfg = sdfg
        self.overlapping = overlapping
        self.names: dict[str, str] = {}

    def of(self, name: str) -> str:
        """The copy of ``name`` on the side it does not live on."""
        if name not in self.names:
            if name in self.overlapping:
                raise NotImplementedError(
                    f"the nested SDFG {self.sdfg.label} takes {name!r} from a container that it also takes through another "
                    "connector and writes, and uses it on the host and on the device: bind the container once"
                )
            on_gpu = not helpers.is_array_stored_on_GPU(self.sdfg, name)
            desc = self.sdfg.arrays[name].clone()
            desc.storage = dtypes.StorageType.GPU_Global if on_gpu else dtypes.StorageType.Default
            desc.transient = True
            self.names[name] = self.sdfg.add_datadesc(helpers.twin_name(name, on_gpu), desc, find_new_name=True)
        return self.names[name]

    def host_names(self, names: Iterable[str]) -> dict[str, str]:
        """What host code reads in place of those of ``names`` that live on the device."""
        return {name: self.of(name) for name in names if helpers.is_array_stored_on_GPU(self.sdfg, name)}

    def rename_interstate_reads(self, edges: list[Edge], reads: OrderedSet[str]) -> None:
        for name, twin in self.host_names(reads).items():
            for edge in edges:
                edge.data.replace(name, twin)

    def rename_in_state(self, state: SDFGState, where: dict[str, bool]) -> None:
        """Point ``state``'s accesses at the twin of every container that is on the side it does not live on, and those of
        its views at a view of the twin."""
        names = OrderedSet(node.data for node in state.data_nodes())
        names |= OrderedSet(edge.data.data for edge in state.edges() if not edge.data.is_empty())
        away = OrderedSet(
            name for name in names if name in where and helpers.is_array_stored_on_GPU(self.sdfg, name) != where[name]
        )
        for access in state.data_nodes():
            if isinstance(access.desc(self.sdfg), data.View):
                origin = sdutil.get_last_view_node(state, access)
                if origin is not None and origin.data in away:
                    away.add(access.data)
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
            node.data for state in self.sdfg.states() for node in state.data_nodes() if helpers.is_written(state, node)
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
    """Stores a view where the container it aliases lives, or in a register inside a kernel, and a transient stream that a
    kernel uses on the device."""
    for state in sdfg.states():
        scopes = state.scope_dict()
        for node in state.data_nodes():
            desc = sdfg.arrays[node.data]
            if isinstance(desc, data.Stream) and desc.transient:
                ends = [end for edge in state.all_edges(node) for end in (edge.src, edge.dst)]
                if any(
                    isinstance(n, (nodes.MapEntry, nodes.MapExit)) and n.schedule in dtypes.GPU_SCHEDULES for n in ends
                ):
                    desc.storage = dtypes.StorageType.GPU_Global
            if not isinstance(desc, data.View):
                continue
            parent = scopes[node]
            if isinstance(parent, nodes.MapEntry) and parent.schedule in dtypes.GPU_SCHEDULES:
                desc.storage = dtypes.StorageType.Register
                continue
            origin = sdutil.get_last_view_node(state, node)
            if origin is not None:
                desc.storage = sdfg.arrays[origin.data].storage
