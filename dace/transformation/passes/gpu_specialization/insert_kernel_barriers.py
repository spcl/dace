# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Places barriers between the threads of a GPU kernel.

Problem: threads run at their own speed. A thread may read an element before another thread wrote it::

    map t (GPU_ThreadBlock): tile[t] = A[t]
                             # <- block barrier: thread t reads what thread t + 1 wrote
    map t (GPU_ThreadBlock): B[t] = tile[t + 1]

Idea: walk the kernel in execution order (:class:`~.helpers.program_walk.ProgramWalk`) and keep the accesses that no
barrier separates from the current point. A barrier goes in front of the first node that conflicts with one of these
accesses. :mod:`~.helpers.kernel_accesses` decides what conflicts and which barrier is wide enough.
"""

import itertools
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from typing import Any

from ordered_set import OrderedSet

from dace import Memlet, dtypes, properties
from dace.codegen import common
from dace.libraries.standard.nodes.sync import Sync, SyncScope
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    ConditionalBlock,
    ContinueBlock,
    ControlFlowBlock,
    LoopRegion,
)
from dace.transformation import gpu_helpers
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow.add_threadblock_map import to_3d_dims
from dace.transformation.passes.gpu_specialization.helpers.kernel_accesses import (
    PUSH,
    TEND,
    KernelAccesses,
    Level,
    barrier_between,
)
from dace.transformation.passes.gpu_specialization.helpers.program_walk import (
    Pending,
    ProgramWalk,
    add_region_waits,
    last_node,
    ordered_children,
)
from dace.transformation.passes.memlet_access_policies.helpers import enclosing_loops


def is_barrier(node: nodes.Node) -> bool:
    return isinstance(node, Sync) and node.scope.name in Level.__members__


class KernelWalk(ProgramWalk):
    """Walks a kernel and collects the barriers it needs. The pending work is the accesses since the last barrier.

    All threads run the code outside thread-block maps. All threads of a warp run the body of a warp map.
    """

    def __init__(self, state: SDFGState, kernel: nodes.MapEntry):
        super().__init__()
        self.accesses = KernelAccesses(state, kernel, self.container)
        self.kernel = kernel
        self.block_size = gpu_helpers.kernel_dimensions(kernel, state.scope_subgraph(kernel)).block_size
        #: The visited nodes of each scope in walk order, and the barrier in front of a node
        self.order: dict[tuple[SDFGState, nodes.EntryNode | None], list[nodes.Node]] = {}
        self.node_waits: dict[tuple[SDFGState, nodes.EntryNode | None], dict[nodes.Node, SyncScope]] = {}
        #: The widest group whose threads all reach this point. ``divergence`` says why it is not wider.
        self.reached = Level.GRID
        self.divergence: str = ""
        #: The widest group that can conflict here. Map iterations are independent.
        self.shared = Level.GRID
        #: Whether the code is in a Sequential map that each block runs for its own range
        self.per_block = False
        self.in_block_map = False
        #: Whether the current SDFG has barriers of its own
        self.has_barriers = False
        self.walk_scope(state, kernel, OrderedSet())

    @contextmanager
    def within(
        self, reached: Level = Level.GRID, shared: Level = Level.GRID, reason: str = "", per_block: bool = False
    ) -> Iterator[None]:
        before = (self.reached, self.shared, self.divergence, self.per_block)
        if reached < self.reached:
            self.reached, self.divergence = reached, reason
        self.shared = min(self.shared, shared)
        self.per_block = self.per_block or per_block
        yield
        self.reached, self.shared, self.divergence, self.per_block = before

    # What conflicts

    def reads_of(self, names: Iterable[str], sdfg: SDFG) -> OrderedSet:
        return self.accesses.reads(sdfg, names, f"a condition or transition in {sdfg.name}")

    def remains(self, accesses: OrderedSet) -> Pending:
        return accesses

    def after_wait(self, pending: Pending, scope: SyncScope | None) -> Pending:
        if scope is None:
            return pending
        level = Level[scope.name]
        return OrderedSet(replace(a, synced=max(a.synced, level)) for a in pending if a.reach > level)

    def needs(self, block: ControlFlowBlock) -> OrderedSet:
        if isinstance(block, ContinueBlock):
            return self.control_code(enclosing_loops(block)[0])
        if isinstance(block, AbstractControlFlowRegion):
            if min(self.accesses.block_level(block), self.accesses.region_level(block)) < self.accesses.widest:
                return self.accesses.in_region(block)  # Barriers cannot all go inside, so check the whole block
        return self.control_code(block)

    def conflict(self, accesses: OrderedSet, pending: Pending) -> SyncScope | None:
        needed = Level.THREAD
        for first, second in itertools.product(pending, accesses):
            if self.per_block:  # Inside such a map, only the threads of one block meet
                first, second = (replace(a, reach=min(a.reach, Level.BLOCK)) for a in (first, second))
            level = barrier_between(first, second)
            if level <= needed or level > self.shared:
                continue
            if self.in_block_map and not (first.collective or second.collective):
                continue
            if level > self.reached:
                if self.has_barriers or {first.kind, second.kind} == {PUSH, TEND}:
                    continue  # The SDFG has its own barriers, or the consume loop retries the pop
                raise ValueError(
                    f"Kernel {self.kernel.map.label}: {second.where} needs a barrier of the {level.name.lower()} after "
                    f"{first.where}, but not all threads reach this point, because they differ in {self.divergence}. "
                    "Move one of the two out of it, or add the barriers to this SDFG by hand"
                )
            needed = level
        return SyncScope[needed.name] if needed else None

    # In which order

    def walk_sdfg(self, sdfg: SDFG, pending: Pending) -> Pending:
        before = self.has_barriers
        self.has_barriers = any(is_barrier(node) for state in sdfg.states() for node in state.nodes())
        after = super().walk_sdfg(sdfg, pending)
        self.has_barriers = before
        return after

    def walk_region(self, region: AbstractControlFlowRegion, pending: Pending) -> Pending:
        with self.within(self.accesses.region_level(region), reason=f"the transitions of {region.label}"):
            return super().walk_region(region, pending)

    def walk_block(self, block: ControlFlowBlock, pending: Pending) -> Pending:
        if not isinstance(block, (ConditionalBlock, LoopRegion)):
            return super().walk_block(block, pending)
        with self.within(self.accesses.block_level(block), reason=f"the condition of {block.label}"):
            return super().walk_block(block, pending)

    def walk_scope(self, state: SDFGState, scope: nodes.EntryNode | None, pending: Pending) -> Pending:
        order = self.order[(state, scope)] = []
        waits = self.node_waits[(state, scope)] = {}
        for node in ordered_children(state, scope):
            if is_barrier(node):
                order.append(node)
                pending = self.after_wait(pending, node.scope)
                continue
            everything = self.accesses.of(state, node)
            enters = self.is_entered(state, node)
            if not everything and not enters:
                continue
            order.append(node)
            is_collective = self.accesses.is_block_collective(state, node)
            if is_collective:
                pending = self.after_wait(pending, SyncScope.BLOCK)
            needs = everything
            if enters:
                needs = self.accesses.to_enter(state, node) | self.accesses.zeroed(state, node)
                # Barriers cannot go inside if the threads part ways there. Then wait for everything before the node.
                inside = (
                    self.accesses.region_level(node.sdfg)
                    if isinstance(node, nodes.NestedSDFG)
                    else self.accesses.map_level(state, node)
                )
                if inside < self.accesses.widest:
                    needs = everything
            wait = self.conflict(needs, pending)
            if wait is not None:
                waits[node] = wait
                pending = self.after_wait(pending, wait)
            if enters:
                pending = self.enter(state, node, pending | self.accesses.to_enter(state, node))
                continue
            if isinstance(node, nodes.MapEntry) and node.map.schedule == dtypes.ScheduleType.GPU_ThreadBlock:
                self.walk_block_map(state, node)
            if self.accesses.has_barrier_tasklet(state, node):
                pending = self.after_wait(pending, SyncScope.BLOCK)
            pending = pending | (self.after_wait(everything, SyncScope.BLOCK) if is_collective else everything)
        return pending

    def is_entered(self, state: SDFGState, node: nodes.Node) -> bool:
        """Whether barriers may go into ``node``: more than one thread runs the same code in it."""
        if isinstance(node, nodes.NestedSDFG):
            return True
        return isinstance(node, nodes.EntryNode) and self.accesses.map_level(state, node) > Level.THREAD

    def enter(self, state: SDFGState, node: nodes.Node, pending: Pending) -> Pending:
        if isinstance(node, nodes.NestedSDFG):
            return self.walk_sdfg(node.sdfg, pending)
        # Threads that run different iterations of a map do not conflict
        level = self.accesses.map_level(state, node)
        per_block = level == Level.BLOCK and node.map.schedule == dtypes.ScheduleType.Sequential
        with self.within(level, shared=level, reason=f"the range of {node.map.label}", per_block=per_block):
            return self.repeat(lambda before: self.walk_scope(state, node, before), pending)

    def walk_block_map(self, state: SDFGState, entry: nodes.MapEntry) -> None:
        """Places barriers inside a thread-block map that has collective accesses.

        Iterations are independent, but warp maps and barrier tasklets still involve a whole warp or block.
        """
        if self.in_block_map or not any(access.collective for access in self.accesses.of(state, entry)):
            return
        self.in_block_map = True
        with self.within(self.threads_in(entry), reason=f"the range of {entry.map.label}"):
            self.walk_scope(state, entry, OrderedSet())
        self.in_block_map = False

    def threads_in(self, entry: nodes.MapEntry) -> Level:
        """Returns whether whole blocks, whole warps or single threads run a thread-block map."""
        sizes = to_3d_dims(list(entry.map.range.size())[::-1])
        if all((size == dim) == True for size, dim in zip(sizes, self.block_size)):
            return Level.BLOCK
        return Level.WARP if (sizes[0] % common.gpu_warp_size() == 0) == True else Level.THREAD


def add_barrier(state: SDFGState, scope: SyncScope) -> Sync:
    sync = Sync("sync_threads", scope=scope)
    state.add_node(sync)
    return sync


def place(walk: KernelWalk) -> int:
    """Adds the barriers that ``walk`` found and returns their number."""
    count = sum(len(waits) for waits in walk.node_waits.values())
    for region, waits in walk.region_waits.items():
        count += add_region_waits(region, waits, add_barrier)
    if not count and not any(is_barrier(node) for order in walk.order.values() for node in order):
        return 0
    for (state, scope), order in walk.order.items():
        waits = walk.node_waits[(state, scope)]
        # Add edges so that code generation keeps the walk order
        for before, node in zip([None, *order], order):
            last = scope if before is None else last_node(state, before)
            if node in waits:
                sync = add_barrier(state, waits[node])
                if last is not None:
                    state.add_nedge(last, sync, Memlet())
                state.add_nedge(sync, node, Memlet())
            elif before is not None and not state.edges_between(last, node):
                state.add_nedge(last, node, Memlet())
    return count


@properties.make_properties
class InsertKernelBarriers(ppl.Pass):
    """Adds barriers to every GPU kernel where two accesses conflict. See the module docstring.

    Runs on expanded kernels. Existing :class:`~dace.libraries.standard.nodes.sync.Sync` nodes stay and count.

    :raises ValueError: A barrier is needed in code that not all threads of the barrier reach, and the SDFG has no
                        barriers of its own.
    """

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.States | ppl.Modifies.Nodes | ppl.Modifies.Edges

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        """:returns: the number of barriers placed, or ``None``."""
        return sum(place(KernelWalk(state, kernel)) for _, state, kernel in gpu_helpers.gpu_kernels(sdfg)) or None
