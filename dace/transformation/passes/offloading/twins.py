# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Creates the twins of containers and inserts the copies between a container and its twin."""

from collections.abc import Iterable
from typing import NamedTuple

from ordered_set import OrderedSet

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import Memlet, data, dtypes, subsets
from dace.sdfg import SDFG, SDFGState
from dace.sdfg import utils as sdutil
from dace.sdfg.state import ControlFlowBlock, ControlFlowRegion
from dace.transformation.passes.memlet_access_policies.helpers import enclosing_loops


class Copy(NamedTuple):
    """Copies ``names`` to one side, in a new state before or after ``block``."""

    region: ControlFlowRegion
    block: ControlFlowBlock
    before: bool
    names: OrderedSet[str]
    to_gpu: bool


class Twins:
    """The twins of the containers of one SDFG. The first use of a twin creates it."""

    def __init__(self, sdfg: SDFG) -> None:
        self.sdfg = sdfg
        self.names: dict[str, str] = {}

    def of(self, name: str) -> str:
        """The name of the twin of ``name``."""
        if name not in self.names:
            on_gpu = not helpers.is_array_stored_on_GPU(self.sdfg, name)
            desc = self.sdfg.arrays[name].clone()
            desc.storage = dtypes.StorageType.GPU_Global if on_gpu else dtypes.StorageType.Default
            desc.transient = True
            if desc.lifetime == dtypes.AllocationLifetime.External:  # the caller only allocates the original
                desc.lifetime = dtypes.AllocationLifetime.SDFG
            self.names[name] = self.sdfg.add_datadesc(f"{'gpu' if on_gpu else 'host'}_{name}", desc, find_new_name=True)
        return self.names[name]

    def host_names(self, names: Iterable[str]) -> dict[str, str]:
        """Maps each of ``names`` that has its home on the device to its twin on the host."""
        return {name: self.of(name) for name in names if helpers.is_array_stored_on_GPU(self.sdfg, name)}

    def rename_in_state(self, state: SDFGState, where: dict[str, bool]) -> None:
        """Makes ``state`` access the twin of each container that is away from its home. A view of the container becomes
        a view of the twin."""
        names = OrderedSet(node.data for node in state.data_nodes())
        names |= OrderedSet(edge.data.data for edge in state.edges() if not edge.data.is_empty())
        away = OrderedSet(
            name for name in names if name in where and helpers.is_array_stored_on_GPU(self.sdfg, name) != where[name]
        )
        rename = {name: self.of(name) for name in helpers.with_views(state, away)}
        if rename:
            state.replace_dict(rename)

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
        """Inserts a state for each planned copy that the program needs.

        Skips a copy to the home if nothing writes the twin. If nothing writes the container at its home, the twin never
        gets old, and one copy to it at the entry of the SDFG is enough. It replaces the other copies to the twin if one
        of them is in a loop or if nothing writes the twin either. An optional container may be None at the entry,
        so its copies stay where the program uses it. A transient that nothing writes at its home has no data to copy.
        """
        written = OrderedSet(
            node.data for state in self.sdfg.states() for node in state.data_nodes() if node.has_writes(state)
        )
        in_loops = OrderedSet(
            name
            for copy in copies
            if enclosing_loops(copy.block)
            for name in copy.names
            if helpers.is_array_stored_on_GPU(self.sdfg, name) != copy.to_gpu
        )
        fills: dict[bool, OrderedSet[str]] = {True: OrderedSet(), False: OrderedSet()}
        for copy in copies:
            needed: OrderedSet[str] = OrderedSet()
            for name in copy.names:
                desc = self.sdfg.arrays[name]
                away = helpers.is_array_stored_on_GPU(self.sdfg, name) != copy.to_gpu
                if away and name not in written and desc.transient and not desc.lifetime.outlives_sdfg:
                    continue
                twin_written = self.names.get(name) in written
                once = name not in written and not desc.optional
                if away and once and (not twin_written or name in in_loops):
                    fills[copy.to_gpu].add(name)
                elif away or twin_written:
                    needed.add(name)
            if needed:
                self.insert_copy_state(copy._replace(names=needed))
        for to_gpu, names in fills.items():
            if names:
                self.insert_copy_state(Copy(self.sdfg, self.sdfg.start_block, True, names, to_gpu))


def place_views_and_streams(sdfg: SDFG) -> None:
    """Stores each view where its container is stored. A view directly in the scope of a kernel becomes a register. A
    transient stream that a kernel uses goes to the device."""
    for state in sdfg.states():
        scopes = state.scope_dict()
        for node in state.data_nodes():
            desc = sdfg.arrays[node.data]
            if isinstance(desc, data.Stream) and desc.transient:
                if any(helpers.is_kernel(end) for edge in state.all_edges(node) for end in (edge.src, edge.dst)):
                    desc.storage = dtypes.StorageType.GPU_Global
            if not isinstance(desc, data.View):
                continue
            parent = scopes[node]
            origin = sdutil.get_last_view_node(state, node)
            if parent is not None and helpers.is_kernel(parent):
                desc.storage = dtypes.StorageType.Register
            elif origin is not None:
                desc.storage = sdfg.arrays[origin.data].storage
