# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Places every wait of the host for queued GPU work.

All GPU work of a program runs on one stream, in order. Only the host has to wait, before it reads data that queued work
may still write, before it writes data that queued work may still use, and before the program returns.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from ordered_set import OrderedSet

from dace import SDFG, SDFGState, data, dtypes
from dace.libraries.standard.helper import GPU_RESIDENT_STORAGES
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.libraries.standard.nodes.sync import GPU_STREAM, STREAM_CONNECTOR, Sync, SyncScope
from dace.memlet import Memlet
from dace.sdfg import InterstateEdge, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    BreakBlock,
    ConditionalBlock,
    ContinueBlock,
    ControlFlowBlock,
    LoopRegion,
    ReturnBlock,
)
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.gpu_specialization.gpu_stream_wiring import GPUStreamWiring
from dace.transformation.passes.gpu_specialization.helpers.gpu_helpers import (
    GPU_STREAM_ARRAY,
    is_gpu_stream_consumer,
)
from dace.transformation.passes.gpu_specialization.helpers.gpu_helpers import STREAM_CONNECTOR as SCOPE_CONNECTOR

#: A container by the SDFG that owns it, or ``UNKNOWN``, which may be any container
Container = tuple[SDFG, str] | None
UNKNOWN: Container = None
#: The nodes whose GPU work is queued
Queue = OrderedSet
#: Stands for everything queued before the nodes of a scope
BEFORE = object()


@dataclass
class Accesses:
    reads: OrderedSet = field(default_factory=OrderedSet)
    writes: OrderedSet = field(default_factory=OrderedSet)

    def add(self, other: "Accesses") -> None:
        self.reads |= other.reads
        self.writes |= other.writes


@dataclass
class NodeWait:
    """A wait inside a state, after the work of ``covers`` and before ``consumers``, or at the end of the scope."""

    covers: list
    consumers: list[nodes.Node]


@dataclass
class RegionWaits:
    """The waits between the blocks of a region: before its start block, on edges, and right after blocks."""

    at_start: bool = False
    edges: OrderedSet = field(default_factory=OrderedSet)
    after: OrderedSet = field(default_factory=OrderedSet)


def overlap(first: OrderedSet, second: OrderedSet) -> bool:
    if not first or not second:
        return False
    return UNKNOWN in first or UNKNOWN in second or not first.isdisjoint(second)


def is_host_wait(node: nodes.Node) -> bool:
    return isinstance(node, Sync) and node.scope in (SyncScope.STREAM, SyncScope.DEVICE)


class QueuedWork:
    """Follows the queued GPU work through a program whose streams are wired, and finds where the host has to wait."""

    def __init__(self, sdfg: SDFG):
        self.sdfg = sdfg
        #: What the queued work of each GPU node accesses
        self.queued: dict[nodes.Node, Accesses] = {}
        self.region_waits: dict[AbstractControlFlowRegion, RegionWaits] = {}
        self.node_waits: dict[tuple[SDFGState, nodes.EntryNode | None], list[NodeWait]] = {}
        #: What is queued when each state starts
        self.queue_before: dict[SDFGState, Queue] = {}
        #: What is queued at the jumps out of each loop and nested SDFG
        self.at_jumps: dict[tuple[type, AbstractControlFlowRegion], Queue] = {}
        self.host_accesses: dict[Any, Accesses] = {}
        self.has_gpu_work: dict[Any, bool] = {}
        self.containers: dict[tuple[SDFG, SDFGState | None, str], Container] = {}
        self.freed_with_sdfg: dict[SDFG, OrderedSet] = {}
        self.walk_region(sdfg, OrderedSet())

    # What accesses what

    def container(self, sdfg: SDFG, name: str, state: SDFGState | None = None) -> Container:
        """The container that ``name`` means in ``sdfg``, through views (of ``state``) and the calls of nested SDFGs."""
        key = (sdfg, state, name)
        if key not in self.containers:
            self.containers[key] = self.find_container(sdfg, name.split(".")[0], state)
        return self.containers[key]

    def find_container(self, sdfg: SDFG, name: str, state: SDFGState | None) -> Container:
        desc = sdfg.arrays[name]
        if isinstance(desc, data.Reference):
            return UNKNOWN
        if isinstance(desc, data.View):
            views = [node for node in state.data_nodes() if node.data == name] if state is not None else []
            viewed = OrderedSet(sdutil.get_last_view_node(state, view) for view in views)
            names = OrderedSet(node.data for node in viewed if node is not None)
            return self.container(sdfg, names[0], state) if len(names) == 1 and None not in viewed else UNKNOWN
        if desc.transient or sdfg.parent_nsdfg_node is None:
            return (sdfg, name)
        call = sdfg.parent_nsdfg_node
        outer = [e.data.data for e in sdfg.parent.in_edges(call) if e.dst_conn == name]
        outer += [e.data.data for e in sdfg.parent.out_edges(call) if e.src_conn == name]
        return self.container(sdfg.parent_sdfg, outer[0], sdfg.parent) if outer else UNKNOWN

    def named_in(self, names: Iterable[str], sdfg: SDFG) -> Accesses:
        """The reads of control-flow code in ``sdfg`` that uses ``names``."""
        return Accesses(OrderedSet(self.container(sdfg, name) for name in names if name in sdfg.arrays))

    def node_accesses(self, state: SDFGState, node: nodes.Node, on_gpu: bool) -> tuple[Accesses, Accesses]:
        """What the host accesses to run or launch ``node``, and what the GPU work that ``node`` queues accesses."""
        host, queued = Accesses(), Accesses()
        if isinstance(node, nodes.AccessNode):
            self.add_direct_copies(state, node, host)
            return host, queued
        last = state.exit_node(node) if isinstance(node, nodes.EntryNode) else node
        operands = [(e, e.dst_conn, node.in_connectors, "reads") for e in state.in_edges(node)]
        operands += [(e, e.src_conn, last.out_connectors, "writes") for e in state.out_edges(last)]
        for edge, connector, connectors, kind in operands:
            if edge.data.is_empty() or state.sdfg.arrays[edge.data.data].dtype == dtypes.gpuStream_t:
                continue
            container = self.container(state.sdfg, edge.data.data, state)
            desc = state.sdfg.arrays[edge.data.data]
            by_host = not on_gpu or passed_by_value(node, desc, connectors.get(connector), kind)
            getattr(host if by_host else queued, kind).add(container)
        if on_gpu and not queued.reads and not queued.writes:
            queued.writes.add(UNKNOWN)
        return host, queued

    def add_direct_copies(self, state: SDFGState, node: nodes.AccessNode, host: Accesses) -> None:
        """Reductions and casts between access nodes have no node of their own, so ``node`` stands for those around it."""
        for edge in state.all_edges(node):
            path = state.memlet_path(edge)
            ends = (path[0].src, path[-1].dst)
            if edge.data.is_empty() or path[-1].dst_conn == "set" or node.desc(state).dtype == dtypes.gpuStream_t:
                continue
            if not all(isinstance(end, nodes.AccessNode) for end in ends):
                continue
            if any(isinstance(e.desc(state), data.View) and sdutil.get_view_edge(state, e) in path for e in ends):
                continue  # The definition of a view
            host.reads.add(self.container(state.sdfg, ends[0].data, state))
            host.writes.add(self.container(state.sdfg, ends[1].data, state))

    def is_active(self, element: Any, state: SDFGState | None = None) -> bool:
        """Whether a node, block or SDFG queues GPU work or waits for it."""
        if element not in self.has_gpu_work:
            if isinstance(element, nodes.NestedSDFG):
                active = self.is_active(element.sdfg)
            elif isinstance(element, nodes.Node):
                active = is_host_wait(element) or is_gpu_stream_consumer(element, state.sdfg, state)
                if not active and isinstance(element, nodes.EntryNode):
                    active = any(self.is_active(child, state) for child in self.children(state, element))
            elif isinstance(element, SDFGState):
                active = any(self.is_active(node, element) for node in self.children(element, None))
            elif isinstance(element, AbstractControlFlowRegion):
                active = any(self.is_active(block) for block in element.nodes())
            else:
                active = False
            self.has_gpu_work[element] = active
        return self.has_gpu_work[element]

    def children(self, state: SDFGState, scope: nodes.EntryNode | None) -> list[nodes.Node]:
        return [node for node in state.scope_children()[scope] if not isinstance(node, nodes.ExitNode)]

    def by_host(self, element: Any, state: SDFGState | None = None) -> Accesses:
        """Everything the host accesses in a node, block or SDFG, launches included."""
        if element not in self.host_accesses:
            self.host_accesses[element] = self.find_host_accesses(element, state)
        return self.host_accesses[element]

    def find_host_accesses(self, element: Any, state: SDFGState | None) -> Accesses:
        result = Accesses()
        if isinstance(element, nodes.NestedSDFG) and self.is_active(element):
            return self.by_host(element.sdfg)
        if isinstance(element, nodes.Node):
            if is_gpu_stream_consumer(element, state.sdfg, state):
                result, self.queued[element] = self.node_accesses(state, element, on_gpu=True)
            elif isinstance(element, nodes.EntryNode) and self.is_active(element, state):
                for edge in state.in_edges(element):
                    if not edge.data.is_empty() and not (edge.dst_conn or "").startswith("IN_"):
                        result.reads.add(self.container(state.sdfg, edge.data.data, state))
                for child in self.children(state, element):
                    result.add(self.by_host(child, state))
            else:
                result, _ = self.node_accesses(state, element, on_gpu=False)
        elif isinstance(element, SDFGState):
            for node in self.children(element, None):
                result.add(self.by_host(node, element))
        elif isinstance(element, ContinueBlock):
            return self.control_code(enclosing_loop(element))
        elif isinstance(element, ReturnBlock):
            return self.after_sdfg(element.sdfg)
        elif isinstance(element, AbstractControlFlowRegion):
            result.add(self.control_code(element))
            for block in element.nodes():
                if not isinstance(block, (ContinueBlock, ReturnBlock)):
                    result.add(self.by_host(block))
            if not isinstance(element, ConditionalBlock):
                for edge in element.edges():
                    result.add(self.named_in(edge.data.read_symbols(), element.sdfg))
        return result

    def control_code(self, region: AbstractControlFlowRegion) -> Accesses:
        """What the conditions, and the init and update of a loop, read."""
        names = OrderedSet(str(s) for code in region.get_meta_codeblocks() for s in code.get_free_symbols())
        return self.named_in(names, region.sdfg)

    def after_sdfg(self, sdfg: SDFG) -> Accesses:
        """What happens on the host when ``sdfg`` returns: its host memory is freed, and the caller of the program may
        use any data."""
        if sdfg is self.sdfg:
            return Accesses(writes=OrderedSet([UNKNOWN]))
        return Accesses(writes=OrderedSet((sdfg, name) for name in sdfg.arrays if frees_host_memory(sdfg, name)))

    def after_scope(self, state: SDFGState, scope: nodes.EntryNode | None) -> Accesses:
        """The host memory that is freed when ``state``, or an iteration of a host scope in it, ends."""
        sdfg = state.sdfg
        if sdfg not in self.freed_with_sdfg:
            # An array whose size is set in the program is freed after the last state that uses it
            known = sdfg.free_symbols
            shared = [name for name in sdfg.shared_transients() if {*map(str, sdfg.arrays[name].free_symbols)} <= known]
            self.freed_with_sdfg[sdfg] = OrderedSet(shared)
        scopes = state.scope_dict()
        outside = OrderedSet(node.data for node in state.data_nodes() if scope is not None and scopes[node] != scope)
        outside |= self.freed_with_sdfg[sdfg]
        here = OrderedSet(node.data for node in self.children(state, scope) if isinstance(node, nodes.AccessNode))
        return Accesses(writes=OrderedSet((sdfg, name) for name in here - outside if frees_host_memory(sdfg, name)))

    def conflict(self, host: Accesses, queue: Queue) -> bool:
        """Whether the host must wait for ``queue`` before the accesses ``host``."""
        for node in queue:
            gpu = self.queued[node]
            if overlap(host.reads, gpu.writes) or overlap(host.writes, gpu.writes) or overlap(host.writes, gpu.reads):
                return True
        return False

    # In which order

    def repeat(self, body: Callable[[Queue], Queue], queue: Queue) -> Queue:
        """What is queued after any number of iterations of ``body``, which takes and returns the queue."""
        while True:
            after = queue | body(queue)
            if after == queue:
                return queue
            queue = after

    def walk_scope(self, state: SDFGState, scope: nodes.EntryNode | None, queue: Queue) -> Queue:
        """Walks the nodes of ``state`` directly in ``scope`` once; returns what is queued after them."""
        waits = self.node_waits[(state, scope)] = []
        #: What each node of the scope leaves in the queue
        left: dict[Any, Queue] = {BEFORE: queue}
        # Per node: the entries of ``left`` that precede it and are in the queue, and those a wait before it covers
        live: dict[nodes.Node, OrderedSet] = {}
        covered: dict[nodes.Node, OrderedSet] = {}
        done = OrderedSet()

        inside = OrderedSet(self.children(state, scope))
        for node in sdutil.dfs_topological_sort(state):
            if node not in inside:
                continue
            here, waited = OrderedSet([BEFORE]), OrderedSet()
            for predecessor in state.predecessors(node):
                if isinstance(predecessor, nodes.ExitNode):
                    predecessor = state.entry_node(predecessor)
                if predecessor in inside:
                    here |= live[predecessor]
                    waited |= covered[predecessor]
            here -= waited

            needed = [entry for entry in here if self.conflict(self.by_host(node, state), left[entry])]
            if needed:
                wait = next((w for w in waits if all(entry in w.covers for entry in needed)), None)
                if wait is None:
                    wait = NodeWait(list(here), [])
                    waits.append(wait)
                wait.consumers.append(node)
                waited |= OrderedSet(wait.covers)
                here -= waited
                done |= waited

            if is_host_wait(node):
                waited |= here
                done |= here
                here = OrderedSet()
            elif node in self.queued:
                left[node] = OrderedSet([node])
                here.add(node)
            elif self.is_active(node, state):
                entering = OrderedSet(work for entry in here for work in left[entry])
                if isinstance(node, nodes.NestedSDFG):
                    left[node] = self.walk_sdfg(node.sdfg, entering)
                else:
                    left[node] = self.repeat(lambda q, entry=node: self.walk_scope(state, entry, q), entering)
                waited |= here
                done |= here
                here = OrderedSet([node])
            live[node], covered[node] = here, waited

        rest = [entry for entry in left if entry not in done]
        queue = OrderedSet(work for entry in rest for work in left[entry])
        if self.conflict(self.after_scope(state, scope), queue):
            waits.append(NodeWait(rest, []))
            return OrderedSet()
        return queue

    def walk_sdfg(self, sdfg: SDFG, queue: Queue) -> Queue:
        return self.walk_region(sdfg, queue) | self.at_jumps.pop((ReturnBlock, sdfg), OrderedSet())

    def walk_block(self, block: ControlFlowBlock, queue: Queue) -> Queue:
        """What is queued after ``block`` if ``queue`` is before it."""
        if isinstance(block, (BreakBlock, ContinueBlock, ReturnBlock)):
            target = block.sdfg if isinstance(block, ReturnBlock) else enclosing_loop(block)
            jump = (type(block), target)
            self.at_jumps[jump] = self.at_jumps.get(jump, OrderedSet()) | queue
            return OrderedSet()
        if isinstance(block, SDFGState):
            self.queue_before[block] = queue
            return self.walk_scope(block, None, queue) if self.is_active(block) else queue
        if isinstance(block, ConditionalBlock):
            after = OrderedSet() if any(condition is None for condition, _ in block.branches) else queue
            for _, branch in block.branches:
                after = after | self.walk_region(branch, queue)
            return after
        if isinstance(block, LoopRegion):

            def iteration(entering: Queue) -> Queue:
                return self.walk_region(block, entering) | self.at_jumps.get((ContinueBlock, block), OrderedSet())

            return self.repeat(iteration, queue) | self.at_jumps.pop((BreakBlock, block), OrderedSet())
        return self.walk_region(block, queue)

    def walk_region(self, region: AbstractControlFlowRegion, queue: Queue) -> Queue:
        """Walks the blocks of ``region`` in order; returns what is queued at its end."""
        if region.number_of_nodes() == 0:
            return queue
        blocks = OrderedSet(sdutil.dfs_topological_sort(region, sources=[region.start_block])) | region.nodes()
        position = {block: index for index, block in enumerate(blocks)}
        at_end = Accesses()
        if isinstance(region, SDFG):
            at_end = self.after_sdfg(region)
        elif isinstance(region, LoopRegion):
            at_end = self.control_code(region)

        on_edge: dict[Any, Queue] = {}
        repeat = True
        while repeat:
            repeat = False
            waits = self.region_waits[region] = RegionWaits()
            result = OrderedSet()
            for block in blocks:
                host = self.by_host(block)
                entering = OrderedSet()
                if block is region.start_block:
                    waits.at_start = self.conflict(host, queue)
                    entering |= OrderedSet() if waits.at_start else queue
                for edge in region.in_edges(block):
                    arriving = on_edge.get(edge, OrderedSet())
                    if self.conflict(host, arriving):
                        waits.edges.add(edge)
                    else:
                        entering |= arriving

                after = self.walk_block(block, entering)
                evaluated = Accesses()
                for edge in region.out_edges(block):
                    evaluated.add(self.named_in(edge.data.read_symbols(), region.sdfg))
                if region.out_degree(block) == 0:
                    evaluated = at_end
                if self.conflict(evaluated, after):
                    waits.after.add(block)
                    after = OrderedSet()

                for edge in region.out_edges(block):
                    known = on_edge.get(edge, OrderedSet())
                    on_edge[edge] = known | after
                    # A cycle without a loop region
                    repeat |= position[edge.dst] <= position[block] and on_edge[edge] != known
                if region.out_degree(block) == 0:
                    result |= after
        return result


def passed_by_value(node: nodes.Node, desc: data.Data, connector: dtypes.typeclass | None, kind: str) -> bool:
    """Whether the host reads or writes the operand ``desc`` of the GPU node ``node`` when it launches it."""
    if desc.storage in GPU_RESIDENT_STORAGES or isinstance(node, CopyLibraryNode):
        return False
    if isinstance(node, nodes.Tasklet):  # An expanded copy or library call
        return not isinstance(connector, dtypes.pointer)
    # A kernel can write host memory only if it is pinned, and reads a pinned array itself
    pinned_array = desc.storage == dtypes.StorageType.CPU_Pinned and not isinstance(desc, data.Scalar)
    return kind == "reads" and not pinned_array


def frees_host_memory(sdfg: SDFG, name: str) -> bool:
    """Whether the generated code frees the host memory of ``name`` before the program ends."""
    desc = sdfg.arrays[name]
    return (
        desc.transient
        and desc.storage not in GPU_RESIDENT_STORAGES
        and desc.dtype != dtypes.gpuStream_t
        and not desc.lifetime.outlives_sdfg
        and not isinstance(desc, (data.View, data.Reference))
    )


def enclosing_loop(block: ControlFlowBlock) -> LoopRegion:
    region = block.parent_graph
    while not isinstance(region, LoopRegion):
        region = region.parent_graph
    return region


def add_wait(state: SDFGState, scope: nodes.EntryNode | None = None) -> Sync:
    """A node in ``state``, or in a host scope of it, that waits for the stream."""
    sync = Sync("gpu_stream_synchronization", scope=SyncScope.STREAM)
    state.add_node(sync)
    connector = f"{STREAM_CONNECTOR}_0"
    sync.add_in_connector(connector, GPU_STREAM)
    source, source_connector = (
        (state.add_access(GPU_STREAM_ARRAY), None) if scope is None else (scope, f"OUT_{SCOPE_CONNECTOR}")
    )
    state.add_edge(source, source_connector, sync, connector, Memlet(f"{GPU_STREAM_ARRAY}[0]"))
    return sync


def add_node_wait(state: SDFGState, scope: nodes.EntryNode | None, wait: NodeWait) -> None:
    sync = add_wait(state, scope)
    for node in wait.covers:
        if node is not BEFORE:
            state.add_nedge(state.exit_node(node) if isinstance(node, nodes.EntryNode) else node, sync, Memlet())
    for consumer in wait.consumers:
        state.add_nedge(sync, consumer, Memlet())
    if scope is not None and not wait.consumers:
        state.add_nedge(sync, state.exit_node(scope), Memlet())


def add_region_waits(region: AbstractControlFlowRegion, waits: RegionWaits) -> int:
    """Adds a state for each wait between the blocks of ``region``; returns their number."""
    for edge in waits.edges:
        state = region.add_state(f"__gpu_sync_before_{edge.dst.label}")
        add_wait(state)
        region.remove_edge(edge)
        region.add_edge(edge.src, state, edge.data)
        region.add_edge(state, edge.dst, InterstateEdge())
    for block in waits.after:
        state = region.add_state(f"__gpu_sync_after_{block.label}")
        add_wait(state)
        for edge in region.out_edges(block):
            region.remove_edge(edge)
            region.add_edge(state, edge.dst, edge.data)
        region.add_edge(block, state, InterstateEdge())
    if waits.at_start:
        start = region.start_block
        state = region.add_state(f"__gpu_sync_before_{start.label}", is_start_block=True)
        add_wait(state)
        region.add_edge(state, start, InterstateEdge())
    return len(waits.edges) + len(waits.after) + waits.at_start


class InsertHostWaits(ppl.Pass):
    """Makes the host wait for queued GPU work before an access that conflicts with it, and before the program returns.

    Runs once, in the pipeline that wires the streams. Work that a callback puts on another stream is not known here, see
    :class:`~dace.transformation.passes.gpu_specialization.codegen_preprocess_passes.SynchronizeStreamUnawareGPUCallbacks`.
    """

    def depends_on(self) -> set[type[ppl.Pass] | ppl.Pass]:
        return {GPUStreamWiring}

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.States

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Returns the number of waits; ``None`` if there is none or the streams were wired before this pipeline."""
        if not pipeline_results.get(GPUStreamWiring.__name__):
            return None
        work = QueuedWork(sdfg)
        count = 0
        for (state, scope), waits in work.node_waits.items():
            for wait in waits:
                add_node_wait(state, scope, wait)
                count += 1
        for region, waits in work.region_waits.items():
            count += add_region_waits(region, waits)
        return count or None
