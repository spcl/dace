# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Makes the threads of a GPU kernel wait for each other where one accesses what another accessed before."""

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
from dace.sdfg.utils import dfs_topological_sort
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
    children,
    last_node,
)
from dace.transformation.passes.memlet_access_policies.helpers import enclosing_loops

BARRIERS = {Level.WARP: SyncScope.WARP, Level.BLOCK: SyncScope.BLOCK, Level.GRID: SyncScope.GRID}
LEVELS = {scope: level for level, scope in BARRIERS.items()}


def is_barrier(node: nodes.Node) -> bool:
    return isinstance(node, Sync) and node.scope in LEVELS


class KernelWalk(ProgramWalk):
    """Follows the accesses since the last barrier through a kernel. Every thread runs its code outside of thread-block
    maps, and every thread of a warp the body of a warp map."""

    def __init__(self, state: SDFGState, kernel: nodes.MapEntry):
        super().__init__()
        self.accesses = KernelAccesses(state, kernel, self.container)
        self.kernel = kernel
        self.block_size = gpu_helpers.kernel_dimensions(kernel, state.scope_subgraph(kernel)).block_size
        #: The units of each scope in the order of the walk, and the barriers in front of them
        self.order: dict[tuple[SDFGState, nodes.EntryNode | None], list[nodes.Node]] = {}
        self.node_waits: dict[tuple[SDFGState, nodes.EntryNode | None], dict[nodes.Node, SyncScope]] = {}
        #: The widest barrier that all its threads reach where the walk is, and what keeps others away
        self.reached = Level.GRID
        self.divergence: str = ""
        #: The widest group of threads whose accesses can conflict there: the iterations of a map are independent
        self.shared = Level.GRID
        self.in_block_map = False
        #: Whether the SDFG where the walk is has barriers of its own
        self.has_barriers = False
        self.walk_scope(state, kernel, OrderedSet())

    @contextmanager
    def within(self, reached: Level = Level.GRID, shared: Level = Level.GRID, reason: str = "") -> Iterator[None]:
        before = (self.reached, self.shared, self.divergence)
        if reached < self.reached:
            self.reached, self.divergence = reached, reason
        self.shared = min(self.shared, shared)
        yield
        self.reached, self.shared, self.divergence = before

    # What conflicts

    def reads_of(self, names: Iterable[str], sdfg: SDFG) -> OrderedSet:
        return self.accesses.reads(sdfg, names, f"a condition or transition in {sdfg.name}")

    def remains(self, accesses: OrderedSet) -> Pending:
        return accesses

    def after_wait(self, pending: Pending, scope: SyncScope | None) -> Pending:
        if scope is None:
            return pending
        level = LEVELS[scope]
        return OrderedSet(replace(a, synced=max(a.synced, level)) for a in pending if a.reach > level)

    def needs(self, block: ControlFlowBlock) -> OrderedSet:
        if isinstance(block, ContinueBlock):
            return self.control_code(enclosing_loops(block)[0])
        if isinstance(block, AbstractControlFlowRegion) and self.level_of(block) < self.accesses.widest:
            # Some barriers cannot go inside
            return self.accesses.in_region(block)
        return self.control_code(block)

    def level_of(self, block: AbstractControlFlowRegion) -> Level:
        return min(self.accesses.block_level(block), self.accesses.region_level(block))

    def conflict(self, accesses: OrderedSet, pending: Pending) -> SyncScope | None:
        needed = Level.THREAD
        for first, second in itertools.product(pending, accesses):
            level = barrier_between(first, second)
            if level <= needed or level > self.shared:
                continue
            if self.in_block_map and not (first.collective or second.collective):
                continue
            if level > self.reached:
                if self.has_barriers or {first.kind, second.kind} == {PUSH, TEND}:
                    continue  # Its author has placed them, or the threads of a consume scope come back for the element
                raise ValueError(
                    f"Kernel {self.kernel.map.label}: {second.where} needs a barrier of the {level.name.lower()} after "
                    f"{first.where}, but not all threads get there, because they differ in {self.divergence}. Move "
                    "one of the two out of it, or place the barriers in this SDFG by hand"
                )
            needed = level
        return BARRIERS.get(needed)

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
        inside = OrderedSet(children(state, scope))
        for node in dfs_topological_sort(state):
            if node not in inside:
                continue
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
                if isinstance(node, nodes.EntryNode) and self.accesses.map_level(state, node) < self.accesses.widest:
                    needs = everything
            wait = self.conflict(needs, pending)
            if wait is not None:
                waits[node] = wait
                pending = self.after_wait(pending, wait)
            if enters:
                pending = self.enter(state, node, pending | self.accesses.to_enter(state, node))
                continue
            if self.is_block_map(node):
                self.walk_block_map(state, node)
            if self.accesses.has_barrier(state, node):
                pending = self.after_wait(pending, SyncScope.BLOCK)
            pending = pending | (self.after_wait(everything, SyncScope.BLOCK) if is_collective else everything)
        return pending

    @staticmethod
    def is_block_map(node: nodes.Node) -> bool:
        return isinstance(node, nodes.MapEntry) and node.map.schedule == dtypes.ScheduleType.GPU_ThreadBlock

    def is_entered(self, state: SDFGState, node: nodes.Node) -> bool:
        """Whether barriers may go into ``node``: more than one thread runs the same code in it."""
        if isinstance(node, nodes.NestedSDFG):
            return True
        return isinstance(node, nodes.EntryNode) and self.accesses.map_level(state, node) > Level.THREAD

    def enter(self, state: SDFGState, node: nodes.Node, pending: Pending) -> Pending:
        if isinstance(node, nodes.NestedSDFG):
            return self.walk_sdfg(node.sdfg, pending)
        # Threads that do not run the same iterations of a map do not conflict in it
        level = self.accesses.map_level(state, node)
        with self.within(level, shared=level, reason=f"the range of {node.map.label}"):
            return self.repeat(lambda before: self.walk_scope(state, node, before), pending)

    def walk_block_map(self, state: SDFGState, entry: nodes.MapEntry) -> None:
        """The iterations of a thread-block map are independent, but a whole warp runs a warp map in it, and the whole
        block a tasklet with a barrier."""
        if self.in_block_map or not any(access.collective for access in self.accesses.of(state, entry)):
            return
        self.in_block_map = True
        with self.within(self.threads_in(entry), reason=f"the range of {entry.map.label}"):
            self.walk_scope(state, entry, OrderedSet())
        self.in_block_map = False

    def threads_in(self, entry: nodes.MapEntry) -> Level:
        """Whether whole blocks or whole warps run a thread-block map."""
        sizes = to_3d_dims(list(entry.map.range.size())[::-1])
        if all((size == dim) == True for size, dim in zip(sizes, self.block_size)):
            return Level.BLOCK
        return Level.WARP if (sizes[0] % common.gpu_warp_size() == 0) == True else Level.THREAD


def add_barrier(state: SDFGState, scope: SyncScope) -> Sync:
    sync = Sync("sync_threads", scope=scope)
    state.add_node(sync)
    return sync


def place(walk: KernelWalk) -> int:
    """Adds the barriers that ``walk`` found; returns their number."""
    count = sum(len(waits) for waits in walk.node_waits.values())
    for region, waits in walk.region_waits.items():
        count += add_region_waits(region, waits, add_barrier)
    if not count and not any(is_barrier(node) for order in walk.order.values() for node in order):
        return 0
    for (state, scope), order in walk.order.items():
        waits = walk.node_waits[(state, scope)]
        # The code of the units must run in the order of the walk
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
    """Places the fewest barriers it can prove enough: one in front of the first part of a kernel that conflicts with an
    access of another thread since the last barrier. It waits for a warp, a block or the grid, as the conflict needs.

    Runs on expanded kernels, whose :class:`~dace.libraries.standard.nodes.sync.Sync` nodes count and stay.

    :raises ValueError: A barrier is needed where not all of its threads arrive.
    """

    CATEGORY: str = "Code Generation"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.States

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        """:returns: the number of barriers placed, or ``None``."""
        return sum(place(KernelWalk(state, kernel)) for _, state, kernel in gpu_helpers.gpu_kernels(sdfg)) or None
