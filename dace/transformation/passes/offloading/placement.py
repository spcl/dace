# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Place every container on the side that runs it, and copy where a container changes sides.

One walk over the structured control flow carries ``where``, the side each container is on, from block to block.
A block wants some containers on one side; the ones that are elsewhere are copied right before it, and its
accesses are renamed to the twin on the side they run. Regions end where they began, so a copy is never
placed on a path that does not need it:

* a loop is entered where its body first uses each container, and every path back to the header (the end of the
  body, ``continue``) and out of it (``break``) restores that location, so the loop's copy-in runs once;
  A container that the loop reads on both sides and never writes is copied before the loop, and then valid on both.
  A container with no location at the loop entry ends each iteration on the side it is stored on;
* the arms of a conditional meet where the first arm leaves each container, or where it was before the
  conditional if no ``else`` makes the arms exhaustive; every other arm copies at its end;
* an optional container may be None where a branch guards it, so a branch never moves it for the blocks around it;
* a ``return`` and the end of the SDFG restore the containers of the signature to the side they came in on.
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

#: Container name -> True when it is on the device, False on the host.
Where = dict[str, bool]


class Placement:
    """Place the containers of one SDFG, given what each of its states wants; run it with :meth:`apply`."""

    def __init__(self, sdfg: SDFG, wants: dict[SDFGState, Wants]) -> None:
        self.sdfg = sdfg
        self.wants = wants
        self.twins = Twins(sdfg)
        self.initial: Where = {
            name: helpers.is_array_stored_on_GPU(sdfg, name)
            for name, desc in sdfg.arrays.items()
            if not desc.transient and helpers.is_array(name, sdfg)
        }
        # Never placed: a transient that one kernel holds, and a shared-memory or register container that no device
        # code uses. Code generation picks the storage of the first inside its kernel.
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
        # The first copy of an argument stands at the entry of the SDFG, unless a loop or a branch comes before it: a
        # run of kernels stays free of host states, which GPUPersistentKernel needs.
        self.seen: OrderedSet[str] = OrderedSet()
        self.at_entry = True
        # Containers that a loop around the current block only reads, and that are up to date on both sides.
        self.on_both_sides: OrderedSet[str] = OrderedSet()
        # A transient that outlives the call is found, and left, where the program uses it first.
        first: Where = {}
        self.first_uses(sdfg, first)
        for name, on_gpu in first.items():
            desc = sdfg.arrays[name]
            if desc.transient and desc.lifetime.outlives_sdfg and name not in self.scope_local:
                self.place_transient(name, on_gpu)
                self.initial[name] = on_gpu

    def apply(self) -> None:
        """Rename the accesses and insert the copies."""
        where, last = self.walk(self.sdfg, dict(self.initial), {})
        if where is not None:
            self.restore(where, self.initial, self.sdfg, last, before=False)
        self.twins.insert_copies(self.copies)
        place_views_and_streams(self.sdfg)

    def walk(self, region: ControlFlowRegion, where: Where, loop_entry: Where) -> tuple[Where | None, ControlFlowBlock]:
        """Walk ``region`` from ``where``; return where it ends (None if it leaves through ``return``, ``break`` or
        ``continue``) and its last block. ``loop_entry`` is where the innermost loop around it is entered."""
        blocks = list(region.bfs_nodes())
        current: Where | None = where
        for index, block in enumerate(blocks):
            assert current is not None
            reads = self.edge_reads(region, block)
            if reads:  # an interstate edge is host code: copy right after the block it leaves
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
                    where[name] = True  # nothing reads the value a copy right before the kernel would bring
        self.move(where, targets, region, state, before=True)
        self.seen |= OrderedSet(node.data for node in state.data_nodes())
        self.twins.rename_in_state(state, where)

    def visit_loop(self, region: ControlFlowRegion, loop: LoopRegion, where: Where) -> None:
        reads = self.header_reads(loop)
        entry: Where = dict.fromkeys(reads, False)
        self.first_uses(loop, entry)
        self.move(where, entry, region, loop, before=True)
        loop.replace_meta_accesses(self.twins.host_names(reads))
        read_only = self.read_on_both_sides(loop) - self.on_both_sides
        for to_gpu in (True, False):
            if names := OrderedSet(name for name in read_only if where[name] != to_gpu):
                self.copies.append(Copy(region, loop, True, names, to_gpu))
        self.on_both_sides |= read_only
        body_end, last = self.walk(loop, dict(where), dict(where))
        if body_end is not None:
            self.restore(body_end, {**self.homes(body_end), **where}, loop, last, before=False)
        self.on_both_sides -= read_only

    def read_on_both_sides(self, loop: LoopRegion) -> OrderedSet[str]:
        """The containers that ``loop`` reads on the host and on the device, and never writes. Not an optional one,
        which may be None."""
        host: OrderedSet[str] = OrderedSet()
        device: OrderedSet[str] = OrderedSet()
        written: OrderedSet[str] = OrderedSet()
        for region in loop.all_control_flow_regions():
            host |= self.header_reads(region)
            for block in region.nodes():
                host |= self.edge_reads(region, block)
                if isinstance(block, SDFGState):
                    host |= self.wants[block].cpu
                    device |= self.wants[block].gpu
                    written |= OrderedSet(node.data for node in block.data_nodes() if node.has_writes(block))
        names = (host & device) - written - self.scope_local
        return OrderedSet(name for name in names if not self.sdfg.arrays[name].optional)

    def visit_conditional(
        self, region: ControlFlowRegion, block: ConditionalBlock, where: Where, loop_entry: Where
    ) -> Where | None:
        reads = self.header_reads(block)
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
        # A path without a location left the container at home, where a state of plain copies may have filled it.
        for arm, end, last in exits:
            self.restore({**self.homes(meeting), **end}, meeting, arm, last, before=False)
        return meeting

    def first_uses(self, region: ControlFlowRegion, entry: Where) -> None:
        """Where ``region`` first uses each container, in program order; the first use wins. The use of an optional
        container in a branch does not count."""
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
            for name in self.header_reads(block):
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
        """Put each container of ``targets`` where it is wanted, copying the ones that are elsewhere next to ``block``.

        A container with no location yet is placed on that side without a copy: a transient lives on the side of
        its first use.
        """
        moved: dict[tuple[bool, bool], OrderedSet[str]] = {}
        for name, on_gpu in targets.items():
            if name in self.scope_local:
                continue
            current = where.get(name)
            first = before and region is self.sdfg and self.at_entry and name in self.initial and name not in self.seen
            self.seen.add(name)
            if current is None and name in self.fixed_storage:  # placed on another path, which left it at home
                current = helpers.is_array_stored_on_GPU(self.sdfg, name)
            where[name] = on_gpu
            if current is None:
                self.place_transient(name, on_gpu)
            elif current != on_gpu and name not in self.on_both_sides:
                moved.setdefault((on_gpu, first), OrderedSet()).add(name)
        for (to_gpu, first), names in moved.items():
            self.copies.append(Copy(region, region.start_block if first else block, before, names, to_gpu))

    def homes(self, names: Iterable[str]) -> Where:
        """The side each container is stored on."""
        return {name: helpers.is_array_stored_on_GPU(self.sdfg, name) for name in names}

    def restore(
        self, where: Where, reference: Where, region: ControlFlowRegion, block: ControlFlowBlock, before: bool
    ) -> None:
        """Copy the containers that ``where`` has somewhere else than ``reference`` back, next to ``block``."""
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
        """The arrays the interstate edges into ``block`` read."""
        reads = self.with_viewed(helpers.interstate_reads(self.sdfg, region.in_edges(block)))
        return OrderedSet(name for name in reads if helpers.is_array(name, self.sdfg))

    def header_reads(self, block: ControlFlowBlock) -> OrderedSet[str]:
        """The containers the header of ``block`` reads."""
        return self.with_viewed(helpers.header_reads(self.sdfg, block))

    def with_viewed(self, reads: OrderedSet[str]) -> OrderedSet[str]:
        """``reads``, with the containers behind the views among them."""
        return reads | OrderedSet(name for view in reads for name in self.twins.viewed_by_control_flow.get(view, ()))
