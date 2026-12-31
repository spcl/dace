# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Decides where each container is stored and where the program copies it.

A *side* is the host or the device. A *container* is an array with storage of its own. Its *home* is the side where it
is stored, and its *twin* is its copy on the other side. A *kernel* is a map or a library node that runs on the device.
All other code is *host code*, including conditions and interstate edges.

The pass visits the blocks in program order and tracks which side holds the current value of each container. If a block
needs a container on the other side, the pass inserts a copy before it. These rules apply:

* State: kernels need their containers on the device. Host code needs them on the host.
* Loop: the copies for the first use of each container run once, before the loop. Every iteration ends with each
  container on the side where the loop started, or at its home if it had no side yet.
* Conditional: all arms end with a container on the same side. If there is an ``else``, the first arm that reaches the
  end decides. Otherwise the side from before the conditional counts.
* Optional container: a conditional does not change its side, because it may be None outside the arm.
* Return and end of the SDFG: each container that outlives the call goes back to its home.

For example, ``A`` is stored on the host, and a loop runs a kernel and a Python callback. The pass inserts four copies::

    copy A -> gpu_A
    for t in range(T):
        kernel(gpu_A)
        copy gpu_A -> A
        callback(A)
        copy A -> gpu_A  # for the next iteration
    copy gpu_A -> A
"""

from collections.abc import Iterable

from ordered_set import OrderedSet

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import data, dtypes
from dace.libraries.standard.helper import CPU_RESIDENT_STORAGES
from dace.sdfg import SDFG, SDFGState
from dace.sdfg.state import (
    BreakBlock,
    ConditionalBlock,
    ContinueBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    ReturnBlock,
)
from dace.transformation.passes.offloading.full_overwrite import overwrites_all_elements
from dace.transformation.passes.offloading.locations import Wants
from dace.transformation.passes.offloading.twins import Copy, Twins, place_views_and_streams

#: The side of each container: True for the device, False for the host.
Where = dict[str, bool]


class Placement:
    """Places the containers of one SDFG. ``wants`` lists the containers that each state needs on each side."""

    def __init__(self, sdfg: SDFG, wants: dict[SDFGState, Wants]) -> None:
        self.sdfg = sdfg
        self.wants = wants
        self.twins = Twins(sdfg)
        self.initial: Where = {
            name: helpers.is_array_stored_on_GPU(sdfg, name)
            for name, desc in sdfg.arrays.items()
            if not desc.transient and helpers.is_array(name, sdfg)
        }
        # These containers keep their storage. Code generation picks the storage of a transient that only one kernel
        # uses. No kernel uses the others, which are in shared memory or registers.
        touching = helpers.kernels_touching(sdfg)
        on_device = OrderedSet(name for state_wants in wants.values() for name in state_wants.gpu)
        self.scope_local = OrderedSet(
            name
            for name, desc in sdfg.arrays.items()
            if (
                desc.transient
                and len(touching.get(name, ())) == 1
                and touching[name][0] is not None
                and not isinstance(desc, (data.View, data.Stream))
            )
            or (desc.storage in (dtypes.StorageType.GPU_Shared, dtypes.StorageType.Register) and name not in on_device)
        )
        self.fixed_storage = OrderedSet(self.scope_local)
        self.copies: list[Copy] = []
        # The first copy of an argument runs at the entry of the SDFG if no loop or branch comes earlier. No copy then
        # separates two kernels, as ``GPUPersistentKernel`` requires.
        self.seen: OrderedSet[str] = OrderedSet()
        self.at_entry = True
        # The home of a transient that outlives the call is the side of its first use.
        first: Where = {}
        self.first_uses(sdfg, first)
        for name, on_gpu in first.items():
            desc = sdfg.arrays[name]
            if desc.transient and desc.lifetime.outlives_sdfg and name not in self.scope_local:
                self.place_transient(name, on_gpu)
                self.initial[name] = on_gpu

    def apply(self) -> None:
        """Renames the accesses and inserts the copies."""
        where, last = self.walk(self.sdfg, dict(self.initial), {})
        if where is not None:
            self.restore(where, self.initial, self.sdfg, last, before=False)
        self.twins.insert_copies(self.copies)
        place_views_and_streams(self.sdfg)

    def walk(self, region: ControlFlowRegion, where: Where, loop_entry: Where) -> tuple[Where | None, ControlFlowBlock]:
        """Visits the blocks of ``region``. ``where`` holds the sides at its start, ``loop_entry`` those at the start of
        the loop around it. Returns the last block and the sides at the end, which are None if no path gets there."""
        blocks = list(region.bfs_nodes())
        current: Where | None = where
        for index, block in enumerate(blocks):
            assert current is not None
            reads = self.edge_reads(region, block)
            if reads:  # the edge is host code: copy after the previous block
                self.move(current, dict.fromkeys(reads, False), region, blocks[index - 1], before=False)
                for edge in region.in_edges(block):
                    edge.data.replace_dict(self.twins.host_names(reads), replace_keys=False)
            if isinstance(block, SDFGState):
                self.visit_state(region, block, current)
            elif isinstance(block, ReturnBlock):
                self.restore(current, self.initial, region, block, before=True)
                return None, block
            elif isinstance(block, (BreakBlock, ContinueBlock)):
                self.restore(current, {**self.homes(current), **loop_entry}, region, block, before=True)
                return None, block
            elif isinstance(block, ConditionalBlock):
                current = self.visit_conditional(region, block, current, loop_entry)
            elif isinstance(block, LoopRegion):
                self.visit_loop(region, block, current)
            elif isinstance(block, ControlFlowRegion):
                current, _ = self.walk(block, current, loop_entry)
            if current is None:
                region.remove_nodes_from(blocks[index + 1 :])  # no path reaches them
                return None, block
            self.at_entry = self.at_entry and isinstance(block, SDFGState)
        return current, blocks[-1]

    def visit_state(self, region: ControlFlowRegion, state: SDFGState, where: Where) -> None:
        wants = self.wants[state]
        targets: Where = {**dict.fromkeys(wants.gpu, True), **dict.fromkeys(wants.cpu, False)}
        for name in wants.gpu:
            accesses = [node for node in state.data_nodes() if node.data == name]
            if where.get(name) is False and len(accesses) == 1 and state.out_degree(accesses[0]) == 0:
                if overwrites_all_elements(state, accesses[0]):
                    where[name] = True  # the kernel needs no old values, so no copy
        self.move(where, targets, region, state, before=True)
        self.seen |= OrderedSet(node.data for node in state.data_nodes())
        self.twins.rename_in_state(state, where)

    def visit_loop(self, region: ControlFlowRegion, loop: LoopRegion, where: Where) -> None:
        reads = helpers.header_reads(self.sdfg, loop)
        entry: Where = dict.fromkeys(reads, False)
        self.first_uses(loop, entry)
        self.move(where, entry, region, loop, before=True)
        loop.replace_meta_accesses(self.twins.host_names(reads))
        body_end, last = self.walk(loop, dict(where), dict(where))
        if body_end is not None:
            self.restore(body_end, {**self.homes(body_end), **where}, loop, last, before=False)

    def visit_conditional(
        self, region: ControlFlowRegion, block: ConditionalBlock, where: Where, loop_entry: Where
    ) -> Where | None:
        reads = helpers.header_reads(self.sdfg, block)
        self.move(where, dict.fromkeys(reads, False), region, block, before=True)
        block.replace_meta_accesses(self.twins.host_names(reads))
        exits = []
        for _, arm in block.branches:
            end, last = self.walk(arm, dict(where), loop_entry)
            if end is not None:
                exits.append((arm, end, last))
        exhaustive = block.branches[-1][0] is None
        if exhaustive and not exits:
            return None
        meeting: Where = dict(exits[0][1]) if exhaustive else dict(where)
        meeting |= {name: on_gpu for name, on_gpu in where.items() if self.sdfg.arrays[name].optional}
        for _, end, _ in exits:
            for name, on_gpu in self.homes(end).items():
                meeting.setdefault(name, on_gpu)
        # A path that never used a container left it at home. Copies outside every map may have filled it there.
        for arm, end, last in exits:
            self.restore({**self.homes(meeting), **end}, meeting, arm, last, before=False)
        return meeting

    def first_uses(self, region: ControlFlowRegion, entry: Where) -> None:
        """Adds to ``entry`` the side of the first use of each container. Skips optional containers in arms."""
        for block in region.bfs_nodes():
            for name in self.edge_reads(region, block):
                entry.setdefault(name, False)
            if isinstance(block, SDFGState):
                wants = self.wants[block]
                for name in wants.gpu:
                    entry.setdefault(name, True)
                for name in wants.cpu:
                    entry.setdefault(name, False)
                continue
            for name in helpers.header_reads(self.sdfg, block):
                entry.setdefault(name, False)
            if isinstance(block, ConditionalBlock):
                in_arms: Where = {}
                for _, arm in block.branches:
                    self.first_uses(arm, in_arms)
                for name, on_gpu in in_arms.items():
                    if not self.sdfg.arrays[name].optional:
                        entry.setdefault(name, on_gpu)
            elif isinstance(block, ControlFlowRegion):
                self.first_uses(block, entry)

    def move(
        self, where: Where, targets: Where, region: ControlFlowRegion, block: ControlFlowBlock, before: bool
    ) -> None:
        """Copies each container of ``targets`` that is on the other side, next to ``block``. A container without a side
        needs no copy: a transient is stored on the side of its first use."""
        moved: dict[tuple[bool, bool], OrderedSet[str]] = {}
        for name, on_gpu in targets.items():
            if name in self.scope_local:
                continue
            current = where.get(name)
            first = before and region is self.sdfg and self.at_entry and name in self.initial and name not in self.seen
            self.seen.add(name)
            if current is None and name in self.fixed_storage:  # another path placed it and left it at home
                current = helpers.is_array_stored_on_GPU(self.sdfg, name)
            where[name] = on_gpu
            if current is None:
                self.place_transient(name, on_gpu)
            elif current != on_gpu:
                moved.setdefault((on_gpu, first), OrderedSet()).add(name)
        for (to_gpu, first), names in moved.items():
            self.copies.append(Copy(region, region.start_block if first else block, before, names, to_gpu))

    def homes(self, names: Iterable[str]) -> Where:
        return {name: helpers.is_array_stored_on_GPU(self.sdfg, name) for name in names}

    def restore(
        self, where: Where, reference: Where, region: ControlFlowRegion, block: ControlFlowBlock, before: bool
    ) -> None:
        """Copies each container of ``where`` back to its side in ``reference``."""
        targets = {name: on_gpu for name, on_gpu in reference.items() if name in where}
        self.move(where, targets, region, block, before)

    def place_transient(self, name: str, on_gpu: bool) -> None:
        desc = self.sdfg.arrays[name]
        if not desc.transient or name in self.fixed_storage:
            return
        if on_gpu:
            desc.storage = dtypes.StorageType.GPU_Global
        elif desc.storage not in CPU_RESIDENT_STORAGES:
            desc.storage = dtypes.StorageType.Default
        self.fixed_storage.add(name)

    def edge_reads(self, region: ControlFlowRegion, block: ControlFlowBlock) -> OrderedSet[str]:
        """The arrays that the interstate edges into ``block`` read."""
        reads = helpers.interstate_reads(self.sdfg, region.in_edges(block))
        return OrderedSet(name for name in reads if helpers.is_array(name, self.sdfg))
