# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Finds what a GPU kernel reads and writes in memory that threads share, and where a barrier is needed.

Problem: threads of a kernel run at their own speed. A thread may read an element before another thread wrote it.
Barriers prevent that, but each barrier costs time.

Idea: :class:`KernelAccesses` records each access with the group of threads that can meet in the element
(:class:`Level`). :func:`barrier_between` compares two accesses. It also asks whether both use the same element
only in the same thread::

    map t (GPU_ThreadBlock): tile[t] = A[t]
    map t (GPU_ThreadBlock): B[t] = tile[t]      # no barrier: thread t reads what thread t wrote
    map t (GPU_ThreadBlock): C[t] = tile[t + 1]  # block barrier: thread t reads what thread t + 1 wrote

:class:`~dace.transformation.passes.gpu_specialization.insert_kernel_barriers.InsertKernelBarriers` places barriers
with these answers. :class:`~dace.transformation.passes.lower_nested_gpu_device_maps.LowerNestedGPUDeviceMaps` uses
the accesses to decide whether nested maps can share one kernel.
"""

from collections.abc import Iterable
from dataclasses import dataclass, replace
from enum import IntEnum
from typing import Any

from ordered_set import OrderedSet

from dace import SDFG, SDFGState, data, dtypes, subsets, symbolic
from dace.libraries.standard.environments.cuda import BlockBarrier, BlockCollective, QueueReset, QueueTask
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.scope import scope_contains_scope
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    BreakBlock,
    ConditionalBlock,
    ContinueBlock,
    ControlFlowBlock,
    LoopRegion,
    ReturnBlock,
)
from dace.transformation.passes.gpu_specialization.helpers.program_walk import (
    UNKNOWN,
    Containers,
    access_node_edges,
    children,
    control_names,
)

READ, WRITE = "read", "write"
#: Operations on a queue. A thread that counts its popped elements or the open tasks "tends" the queue.
#: A consume scope tends the queue in a loop until no task is left.
PUSH, POP, TEND = "push to a queue", "pop from a queue", "tend a queue"


class Level(IntEnum):
    """A group of threads, from one thread to the whole grid."""

    THREAD = 0
    WARP = 1
    BLOCK = 2
    GRID = 3


#: The widest group of threads that agree on the parameters of a map. All threads agree for other schedules.
PARAMETER_LEVELS = {
    dtypes.ScheduleType.GPU_Device: Level.BLOCK,
    dtypes.ScheduleType.GPU_Persistent: Level.BLOCK,
    dtypes.ScheduleType.GPU_ThreadBlock: Level.THREAD,
    dtypes.ScheduleType.GPU_Warp: Level.WARP,
}


def declares(node: nodes.CodeNode, *environments: type) -> bool:
    """Whether ``node`` has one of the ``environments``, which declare effects that memlets do not show."""
    return any(environment.full_class_path() in node.environments for environment in environments)


@dataclass(frozen=True)
class Spread:
    """The range of a thread-block or warp map, and its dimensions with more than one iteration."""

    ranges: tuple[str, ...]
    dimensions: frozenset[int]


@dataclass(frozen=True)
class Access:
    container: Any
    #: ``READ``, ``WRITE``, a queue operation, or the operation of an atomic update
    kind: str
    #: The accessing node, for error messages
    where: str
    #: The widest group of threads that can meet in one element
    reach: Level
    #: The enclosing thread-block and warp maps. None if there is none, or if iterations may move between threads or warps.
    threads: Spread | None = None
    warps: Spread | None = None
    #: Indices that differ between map iterations: (schedule, map dimension, array, array dimension, index)
    apart: frozenset = frozenset()
    #: Whether a whole warp or block makes this access together, even inside a thread-block map
    collective: bool = False
    #: The widest barrier after this access
    synced: Level = Level.THREAD


def barrier_between(first: Access, second: Access) -> Level:
    """Returns the group that must wait between ``first`` and ``second``. ``THREAD`` means no barrier."""
    if first.container != second.container and UNKNOWN not in (first.container, second.container):
        return Level.THREAD
    if first.kind == second.kind != WRITE or {first.kind, second.kind} == {POP, TEND}:
        return Level.THREAD
    needed = max(first.reach, second.reach)
    if needed == Level.BLOCK:
        if stay_apart(first, second, dtypes.ScheduleType.GPU_ThreadBlock, first.threads, second.threads):
            needed = Level.THREAD
        elif stay_apart(first, second, dtypes.ScheduleType.GPU_Warp, first.warps, second.warps):
            needed = Level.WARP
    return needed if needed > first.synced else Level.THREAD


def stay_apart(
    first: Access, second: Access, schedule: dtypes.ScheduleType, spread: Spread | None, other: Spread | None
) -> bool:
    """Whether both accesses hit an element only from the same thread (or warp).

    Needs equal map ranges, and the same index in every map dimension with more than one iteration.
    """
    if spread is None or spread != other:
        return False
    return spread.dimensions <= {dim for kind, dim, *_ in first.apart & second.apart if kind == schedule}


@dataclass(frozen=True)
class Fact:
    """``target`` is computed from ``sources``. Threads agree on it only as widely as on every source, and at most ``limit``."""

    target: Any
    sources: tuple
    limit: Level = Level.GRID
    changes: bool = False
    #: Whether ``target`` gets a value only once per kernel iteration, even if ``sources`` change later
    once: bool = False


def changing_targets(facts: Iterable[Fact]) -> OrderedSet:
    """Returns the targets that change in the kernel, directly or through their sources."""
    facts = list(facts)
    changing = OrderedSet(fact.target for fact in facts if fact.changes)
    before = None
    while before != len(changing):
        before = len(changing)
        changing |= OrderedSet(fact.target for fact in facts if any(source in changing for source in fact.sources))
    return changing


class KernelAccesses:
    """The accesses of one kernel.

    A name is a pair (SDFG, string). For a container, the SDFG is the one that owns the data.
    """

    def __init__(self, state: SDFGState, kernel: nodes.MapEntry, containers: Containers, with_private: bool = False):
        self.container = containers
        #: Whether to record accesses to private memory too
        self.with_private = with_private
        inside = state.scope_subgraph(kernel, include_entry=False).all_nodes_recursive()
        #: Whether blocks can conflict. The blocks of a single device map run independent iterations.
        self.blocks_share_work = kernel.map.schedule == dtypes.ScheduleType.GPU_Persistent or any(
            isinstance(node, nodes.MapEntry) and node.map.schedule in dtypes.GPU_KERNEL_SCHEDULES for node, _ in inside
        )
        self.widest = Level.GRID if self.blocks_share_work else Level.BLOCK
        self.facts: list[Fact] = []
        #: The thread-block or warp map dimension of each map parameter
        self.axes: dict[Any, tuple[dtypes.ScheduleType, int]] = {}
        #: The innermost thread-block and warp map of each scope
        self.maps: dict[tuple[SDFGState, nodes.EntryNode | None], dict[dtypes.ScheduleType, nodes.MapEntry]] = {}
        self.known: dict[Any, OrderedSet] = {}
        #: Whether the currently visited code may run several times per kernel iteration
        self.repeats = False
        self.learn_map(state, kernel, (), {})
        self.levels, self.changing = self.solve()
        #: The names that take several values in one kernel iteration
        self.varying = changing_targets(fact for fact in self.facts if not fact.once)

    # Which threads agree on a value

    def names(self, sdfg: SDFG, names: Iterable[str], state: SDFGState | None = None) -> tuple:
        return tuple(
            self.container(sdfg, n, state) if n.split(".")[0] in sdfg.arrays else (sdfg, n) for n in map(str, names)
        )

    def is_common(self, container: Any) -> bool:
        if container is UNKNOWN:
            return True
        owner, name = container
        return name in owner.arrays and owner.arrays[name].storage in dtypes.GPU_KERNEL_ACCESSIBLE_STORAGES

    def level(self, names: Iterable[Any]) -> Level:
        """The widest group of threads that agree on all of ``names``."""
        return min((self.levels.get(name, Level.GRID) for name in names), default=Level.GRID)

    def solve(self) -> tuple[dict[Any, Level], OrderedSet]:
        common = OrderedSet(s for fact in self.facts for s in (fact.target, *fact.sources) if self.is_common(s))
        levels = {fact.target: Level.GRID for fact in self.facts}
        for container in common:
            # Threads that read one element agree. Each thread pops its own element from a queue.
            is_queue = container is not UNKNOWN and isinstance(container[0].arrays[container[1]], data.Stream)
            levels[container] = Level.THREAD if is_queue else self.reach(container)
        before = None
        while before != levels:
            before = dict(levels)
            for fact in self.facts:
                if fact.target not in common:
                    sources = [levels.get(source, Level.GRID) for source in fact.sources]
                    levels[fact.target] = min([levels[fact.target], fact.limit, *sources])
        return levels, changing_targets(self.facts) | common

    def learn_scope(self, state: SDFGState, scope: nodes.EntryNode | None, controls: tuple, maps: dict) -> None:
        self.maps[(state, scope)] = maps
        for node in children(state, scope):
            if isinstance(node, nodes.EntryNode):
                self.learn_map(state, node, controls, maps)
            elif isinstance(node, nodes.NestedSDFG):
                for symbol, value in node.symbol_mapping.items():
                    # ``symlist`` finds no symbols in a plain string
                    sources = self.names(state.sdfg, symbolic.symlist(symbolic.pystr_to_symbolic(value)), state)
                    self.facts.append(Fact((node.sdfg, symbol), sources, once=not self.repeats))
                    if (state.sdfg, str(value)) in self.axes:
                        self.axes[(node.sdfg, symbol)] = self.axes[(state.sdfg, str(value))]
                self.learn_region(node.sdfg, controls, maps)
            elif isinstance(node, nodes.CodeNode):
                same_code = isinstance(node, nodes.Tasklet) and node.language == dtypes.Language.Python
                used = self.names(state.sdfg, node.free_symbols, state)
                for edge in state.in_edges(node):
                    used += self.names(state.sdfg, used_names(edge), state)
                limit = Level.GRID if same_code and not node.location else Level.THREAD
                if self.is_block_collective(state, node):
                    used, limit = (), Level.BLOCK
                for edge in state.out_edges(node):
                    if not edge.data.is_empty():
                        offsets = self.names(state.sdfg, edge.data.free_symbols, state)
                        target = self.container(state.sdfg, edge.data.data, state)
                        self.facts.append(Fact(target, used + offsets + controls, limit, changes=True))
            elif isinstance(node, nodes.AccessNode):
                for edge, source, target in direct_copies(state, node):
                    is_collective = self.is_block_collective(state, source)
                    values = [] if is_collective else [source.data]
                    sources = self.names(state.sdfg, [*values, *edge.data.free_symbols], state)
                    limit = Level.BLOCK if is_collective else Level.GRID
                    target = self.container(state.sdfg, target.data, state)
                    self.facts.append(Fact(target, sources + controls, limit, changes=True))

    def learn_map(self, state: SDFGState, entry: nodes.EntryNode, controls: tuple, maps: dict) -> None:
        inputs = OrderedSet()
        for edge in sdutil.dynamic_map_inputs(state, entry):
            inputs.add((state.sdfg, edge.dst_conn))
            source = self.names(state.sdfg, used_names(edge), state)
            self.facts.append(Fact((state.sdfg, edge.dst_conn), source, changes=True))
        parameters, repeats = (), True
        if isinstance(entry, nodes.MapEntry):
            schedule = entry.map.schedule
            ranges = tuple(inputs) + self.names(state.sdfg, entry.map.range.free_symbols, state)
            limit = PARAMETER_LEVELS.get(schedule, Level.GRID)
            is_kernel = not self.maps
            spreads = schedule in (dtypes.ScheduleType.GPU_ThreadBlock, dtypes.ScheduleType.GPU_Warp)
            repeats = not (is_kernel or spreads)
            for dim, parameter in enumerate(entry.map.params):
                parameters += ((state.sdfg, parameter),)
                self.facts.append(Fact((state.sdfg, parameter), ranges, limit, changes=repeats))
                if spreads:
                    key, axis = (state.sdfg, parameter), (schedule, dim)
                    # Two maps may give one name different dimensions. Then the name proves nothing.
                    self.axes[key] = axis if self.axes.get(key, axis) == axis else None
            if spreads:
                # A nested thread-block map does not give each thread its own iteration
                maps = maps | {schedule: None if schedule in maps else entry}
            if is_kernel:
                parameters = ()  # All threads run the kernel body
        before = self.repeats
        self.repeats = before or repeats
        self.learn_scope(state, entry, controls + parameters, maps)
        self.repeats = before

    def is_assigned_once(self, sdfg: SDFG, symbol: str) -> bool:
        assignments = sum(symbol in edge.data.assignments for edge in sdfg.all_interstate_edges())
        passed = sdfg.parent_nsdfg_node is not None and symbol in sdfg.parent_nsdfg_node.symbol_mapping
        return not self.repeats and assignments == 1 and not passed

    def learn_region(self, region: AbstractControlFlowRegion, controls: tuple, maps: dict) -> None:
        sdfg = region.sdfg
        before = self.repeats
        self.repeats = before or isinstance(region, LoopRegion) or region.has_cycles()
        for edge in region.edges():
            controls += self.names(sdfg, edge.data.condition.get_free_symbols())
        for edge in region.edges():
            for symbol, value in edge.data.assignments.items():
                sources = self.names(sdfg, symbolic.free_symbols_and_functions(value) | symbolic.arrays(value))
                once = self.is_assigned_once(sdfg, symbol)
                self.facts.append(Fact((sdfg, symbol), sources + controls, changes=True, once=once))
        for block in region.nodes():
            if isinstance(block, SDFGState):
                self.learn_scope(block, None, controls, maps)
            elif isinstance(block, AbstractControlFlowRegion):
                decides = self.names(sdfg, control_names(block) | names_of_jumps(block))
                if isinstance(block, LoopRegion) and block.loop_variable:
                    self.facts.append(Fact((sdfg, block.loop_variable), decides, changes=True))
                self.learn_region(block, controls + decides, maps)
        self.repeats = before

    def block_level(self, block: ControlFlowBlock) -> Level:
        """The widest group of threads that agree on the conditions of ``block``."""
        return self.level(self.names(block.sdfg, control_names(block) | names_of_jumps(block)))

    def region_level(self, region: AbstractControlFlowRegion) -> Level:
        """The widest group of threads that take the same edges in ``region``."""
        names = OrderedSet(str(name) for edge in region.edges() for name in edge.data.condition.get_free_symbols())
        return self.level(self.names(region.sdfg, names | names_of_jumps(region)))

    def map_level(self, state: SDFGState, entry: nodes.EntryNode) -> Level:
        """The widest group of threads that run the same iterations of a map."""
        if not isinstance(entry, nodes.MapEntry):
            return Level.THREAD
        return self.level((state.sdfg, parameter) for parameter in entry.map.params)

    # Who accesses what

    def reads(self, sdfg: SDFG, names: Iterable[str], where: str, state: SDFGState | None = None) -> OrderedSet:
        """The reads of an expression that uses ``names``."""
        found = OrderedSet()
        for name in names:
            if str(name).split(".")[0] in sdfg.arrays:
                container = self.container(sdfg, str(name), state)
                if self.with_private or self.is_common(container):
                    found.add(Access(container, READ, where, self.reach(container)))
        return found

    def reach(self, container: Any) -> Level:
        if container is UNKNOWN:
            return self.widest
        owner, name = container
        return Level.BLOCK if owner.arrays[name].storage == dtypes.StorageType.GPU_Shared else self.widest

    def control_reads(self, region: AbstractControlFlowRegion) -> OrderedSet:
        """The reads of the conditions and transitions of ``region``."""
        found = self.reads(region.sdfg, control_names(region), region.label)
        for edge in region.edges():
            found |= self.reads(region.sdfg, edge.data.read_symbols(), f"the end of {edge.src.label}")
        return found

    def in_region(self, region: AbstractControlFlowRegion) -> OrderedSet:
        """All accesses in ``region``."""
        found = self.control_reads(region)
        for block in region.nodes():
            if isinstance(block, SDFGState):
                for node in children(block, None):
                    found |= self.of(block, node)
            elif isinstance(block, AbstractControlFlowRegion):
                found |= self.in_region(block)
        return found

    def of(self, state: SDFGState, node: nodes.Node) -> OrderedSet:
        """All accesses of ``node``, including its scope or nested SDFG."""
        if node not in self.known:
            self.known[node] = self.find(state, node)
        return self.known[node]

    def to_enter(self, state: SDFGState, node: nodes.Node) -> OrderedSet:
        """The reads that start a scope or nested SDFG: the range or the argument offsets."""
        found = OrderedSet()
        edges = sdutil.dynamic_map_inputs(state, node) if isinstance(node, nodes.EntryNode) else state.all_edges(node)
        for edge in edges:
            names = used_names(edge) if isinstance(node, nodes.EntryNode) else edge.data.free_symbols
            found |= self.reads(state.sdfg, names, node.label, state)
        return found

    def zeroed(self, state: SDFGState, node: nodes.Node) -> OrderedSet:
        """The writes that zero shared memory when a scope or nested SDFG starts. A barrier follows them."""
        if isinstance(node, nodes.NestedSDFG):
            accessed = [(n, s) for s in node.sdfg.states() for n in s.data_nodes()]
        else:
            accessed = [(n, state) for n in children(state, node) if isinstance(n, nodes.AccessNode)]
        return OrderedSet(
            Access((s.sdfg, n.data), WRITE, node.label, Level.BLOCK)
            for n, s in accessed
            if n.setzero and n.desc(s).transient and n.desc(s).storage == dtypes.StorageType.GPU_Shared
        )

    def find(self, state: SDFGState, node: nodes.Node) -> OrderedSet:
        if isinstance(node, nodes.NestedSDFG):
            return self.to_enter(state, node) | self.zeroed(state, node) | self.in_region(node.sdfg)
        if isinstance(node, nodes.EntryNode):
            found = self.to_enter(state, node) | self.zeroed(state, node)
            for child in children(state, node):
                found |= self.of(state, child)
            return found
        found = OrderedSet()
        if isinstance(node, nodes.AccessNode):
            for edge, source, target in direct_copies(state, node):
                kind = self.write_kind(state, edge)
                found |= self.reads(state.sdfg, edge.data.free_symbols, node.data, state)
                found |= self.access(state, node, source.data, READ) | self.access(state, node, target.data, kind)
            return found
        resets = declares(node, QueueReset)
        for edge in state.all_edges(node):
            if edge.data.is_empty():
                continue
            found |= self.reads(state.sdfg, edge.data.free_symbols, node.label, state)
            kind = READ if edge.dst is node else self.write_kind(state, edge)
            for access in self.access(state, node, edge.data.data, kind, edge.data.subset):
                found.add(replace(access, kind=WRITE) if resets else access)
        if declares(node, BlockBarrier):  # Such a tasklet also uses shared memory of its own
            found.add(
                Access((state.sdfg, f"scratch memory of {node.guid}"), WRITE, node.label, Level.BLOCK, collective=True)
            )
        return found

    def is_block_collective(self, state: SDFGState, node: nodes.Node) -> bool:
        """Whether the whole block runs ``node`` together: a declared tasklet, or a pop into shared memory."""
        if isinstance(node, nodes.CodeNode):
            return declares(node, BlockCollective)
        return (
            isinstance(node, nodes.AccessNode)
            and isinstance(node.desc(state), data.Stream)
            and any(
                target.desc(state).storage == dtypes.StorageType.GPU_Shared
                for _, source, target in access_node_edges(state, node)
                if source is node and not isinstance(target.desc(state), data.Stream)
            )
        )

    def has_barrier_tasklet(self, state: SDFGState, node: nodes.Node) -> bool:
        """Whether a tasklet in ``node`` contains a block barrier."""
        inside = [node]
        if isinstance(node, nodes.EntryNode):
            inside = [n for n, _ in state.scope_subgraph(node).all_nodes_recursive()]
        return any(isinstance(n, nodes.CodeNode) and declares(n, BlockBarrier) for n in inside)

    @staticmethod
    def write_kind(state: SDFGState, edge: Any) -> str:
        from dace.codegen.targets.cpp import is_write_conflicted  # The code generators import this module

        return f"update {edge.data.wcr}" if edge.data.wcr and is_write_conflicted(state, edge) else WRITE

    def access(
        self, state: SDFGState, node: nodes.Node, name: str, kind: str, subset: subsets.Subset | None = None
    ) -> OrderedSet:
        """Returns the access of ``node`` to ``name``. Returns an empty set for private memory."""
        container = self.container(state.sdfg, name, state)
        desc = state.sdfg.arrays[name]
        if not (self.with_private or self.is_common(container)) or (
            container is UNKNOWN and desc.storage not in dtypes.GPU_KERNEL_ACCESSIBLE_STORAGES
        ):
            return OrderedSet()
        if isinstance(desc, data.Stream):
            counts = isinstance(node, nodes.AccessNode) and data.Stream.NUM_POPPED_CONNECTOR in node.out_connectors
            tends = counts or (isinstance(node, nodes.Tasklet) and declares(node, QueueTask))
            kind = TEND if tends else POP if kind == READ else PUSH
        around = self.maps[(state, state.entry_node(node))]
        block, warp = (around.get(s) for s in (dtypes.ScheduleType.GPU_ThreadBlock, dtypes.ScheduleType.GPU_Warp))
        apart = frozenset()
        if isinstance(subset, subsets.Range) and self.is_fixed(state.sdfg, name):
            apart = frozenset(self.indices_apart(state.sdfg, name, subset))
        where = node.label if block is None else f"{block.label} ({node.label})"
        return OrderedSet(
            [
                Access(
                    container,
                    kind,
                    where,
                    self.reach(container),
                    threads=self.spread(block),
                    warps=self.spread(warp),
                    apart=apart,
                    collective=warp is not None,
                )
            ]
        )

    def spread(self, entry: nodes.MapEntry | None) -> Spread | None:
        # Beyond three dimensions, threads share iterations
        if entry is None or len(entry.map.params) > 3:
            return None
        owner = next(state.sdfg for state, scope in self.maps if scope is entry)
        if any((owner, str(s)) in self.changing for s in entry.map.range.free_symbols):
            return None
        sizes = entry.map.range.size()
        ranges = tuple(str(r) for r in entry.map.range)
        return Spread(ranges, frozenset(dim for dim, size in enumerate(sizes) if (size == 1) != True))

    def is_fixed(self, sdfg: SDFG, name: str) -> bool:
        """Whether ``name`` means the same memory in all threads for the whole kernel."""
        while not isinstance(sdfg.arrays[name], data.View):
            call = sdfg.parent_nsdfg_node
            if (
                sdfg.arrays[name].transient
                or call is None
                or (sdfg.parent, sdfg.parent.entry_node(call)) not in self.maps
            ):
                return True
            edges = list(sdfg.parent.edges_by_connector(call, name))
            symbols = [(sdfg.parent_sdfg, str(s)) for e in edges for s in e.data.free_symbols]
            if not edges or any(s in self.changing or s in self.axes for s in symbols):
                return False
            sdfg, name = sdfg.parent_sdfg, edges[0].data.data
        return False

    def indices_apart(self, sdfg: SDFG, name: str, subset: subsets.Range) -> Iterable[tuple]:
        """The single indices of ``subset`` that differ between iterations of a surrounding map."""
        for dim, (begin, end, _) in enumerate(subset.ranges):
            symbols = {(sdfg, str(symbol)): symbol for symbol in symbolic.symlist(begin).values()}
            moving = [key for key in symbols if key in self.axes]
            if (
                begin != end
                or len(moving) != 1
                or self.axes[moving[0]] is None
                or any(k in self.changing for k in symbols)
            ):
                continue
            (key,) = moving
            step = begin.diff(symbols[key])
            if step.is_number and step != 0:
                # Store offset and step, not the expression: the two maps may name the parameter differently
                yield (*self.axes[key], (sdfg, name), dim, str((begin.subs(symbols[key], 0), step)))


def names_of_jumps(region: AbstractControlFlowRegion) -> OrderedSet:
    """The names in the conditions that guard a break, continue or return."""
    jumps = (ReturnBlock,) if isinstance(region, SDFG) else (BreakBlock, ContinueBlock, ReturnBlock)
    if not isinstance(region, (SDFG, LoopRegion)):
        return OrderedSet()
    names = OrderedSet()
    for block in region.all_control_flow_blocks():
        if isinstance(block, ConditionalBlock) and any(isinstance(b, jumps) for b in block.all_control_flow_blocks()):
            names |= control_names(block)
    return names


def used_names(edge: Any) -> OrderedSet:
    """The container and subset names of a memlet."""
    return OrderedSet() if edge.data.is_empty() else OrderedSet([edge.data.data, *map(str, edge.data.free_symbols)])


def copy_site(state: SDFGState, source: nodes.AccessNode, target: nodes.AccessNode) -> nodes.AccessNode:
    """Returns the access node whose scope runs the copy. A copy into an inner scope runs at ``target``."""
    scopes = state.scope_dict()
    is_staged_in = scopes[source] is not scopes[target] and scope_contains_scope(scopes, source, target)
    return target if is_staged_in else source


def direct_copies(state: SDFGState, node: nodes.AccessNode) -> Iterable[tuple[Any, nodes.AccessNode, nodes.AccessNode]]:
    """The :func:`access_node_edges` of ``node`` that run in the scope of ``node``."""
    for edge, source, target in access_node_edges(state, node):
        if node is copy_site(state, source, target):
            yield edge, source, target
