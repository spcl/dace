# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Places every wait of the host for queued GPU work.

All GPU work of a program runs on one stream, in order. Only the host has to wait, before it reads data that queued work
may still write, before it writes data that queued work may still use, and before the program returns.
"""

import warnings
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from ordered_set import OrderedSet

from dace import SDFG, SDFGState, data, dtypes, symbolic
from dace.libraries.standard.helper import GPU_RESIDENT_STORAGES
from dace.libraries.standard.nodes.sync import GPU_STREAM, STREAM_CONNECTOR, Sync, SyncScope
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.state import AbstractControlFlowRegion, ConditionalBlock, ContinueBlock, ControlFlowBlock, ReturnBlock
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.gpu_specialization.gpu_stream_wiring import GPUStreamWiring
from dace.transformation.passes.gpu_specialization.helpers.gpu_helpers import (
    GPU_STREAM_ARRAY,
    Side,
    has_stream_connector,
    is_gpu_stream_consumer,
    operand_users,
    wait_for_device_after,
)
from dace.transformation.passes.gpu_specialization.helpers.gpu_helpers import STREAM_CONNECTOR as SCOPE_CONNECTOR
from dace.transformation.passes.gpu_specialization.helpers.program_walk import (
    UNKNOWN,
    Pending,
    ProgramWalk,
    access_node_edges,
    add_region_waits,
    children,
    last_node,
)
from dace.transformation.passes.memlet_access_policies.helpers import enclosing_loops


@dataclass
class Accesses:
    reads: OrderedSet = field(default_factory=OrderedSet)
    writes: OrderedSet = field(default_factory=OrderedSet)

    def add(self, other: "Accesses") -> None:
        self.reads |= other.reads
        self.writes |= other.writes

    def __or__(self, other: "Accesses") -> "Accesses":
        return Accesses(self.reads | other.reads, self.writes | other.writes)


@dataclass
class NodeWait:
    """A wait inside a state for ``queue``: after the nodes ``after`` and before ``consumers``, or at the end of the scope."""

    queue: Pending
    after: list[nodes.Node]
    consumers: list[nodes.Node]


def overlap(first: OrderedSet, second: OrderedSet) -> bool:
    if not first or not second:
        return False
    return UNKNOWN in first or UNKNOWN in second or not first.isdisjoint(second)


def is_host_wait(node: nodes.Node) -> bool:
    return isinstance(node, Sync) and node.scope in (SyncScope.STREAM, SyncScope.DEVICE)


class QueuedWork(ProgramWalk):
    """Follows the queued GPU work through a program whose streams are wired, and finds where the host has to wait."""

    def __init__(self, sdfg: SDFG):
        super().__init__()
        self.sdfg = sdfg
        #: What the queued work of each GPU node accesses
        self.queued: dict[nodes.Node, Accesses] = {}
        self.node_waits: dict[tuple[SDFGState, nodes.EntryNode | None], list[NodeWait]] = {}
        self.host_accesses: dict[Any, Accesses] = {}
        self.walk_region(sdfg, OrderedSet())

    # What accesses what

    def reads_of(self, names: Iterable[str], sdfg: SDFG, state: SDFGState | None = None) -> Accesses:
        return Accesses(OrderedSet(self.container(sdfg, name, state) for name in names if name in sdfg.arrays))

    def needs(self, block: ControlFlowBlock) -> Accesses:
        # The host waits before a whole loop, so that no wait moves into it, but only in the branch that needs it
        return self.control_code(block) if isinstance(block, ConditionalBlock) else self.by_host(block)

    def add_offsets(self, state: SDFGState, edge: MultiConnectorEdge[Memlet], host: Accesses) -> None:
        """The containers in the subsets of ``edge``: the host evaluates them to run or launch what the edge belongs to."""
        host.add(self.reads_of(edge.data.free_symbols, state.sdfg, state))

    def node_accesses(self, state: SDFGState, node: nodes.Node, on_gpu: bool) -> tuple[Accesses, Accesses]:
        """What the host accesses to run or launch ``node``, and what the GPU work that ``node`` queues accesses."""
        host, queued = Accesses(), Accesses()
        if isinstance(node, nodes.AccessNode):
            self.add_direct_copies(state, node, host)
            return host, queued
        last = state.exit_node(node) if isinstance(node, nodes.EntryNode) else node  # A kernel
        operands = [(e, node.in_connectors.get(e.dst_conn), "reads") for e in state.in_edges(node)]
        operands += [(e, last.out_connectors.get(e.src_conn), "writes") for e in state.out_edges(last)]
        for edge, connector, kind in operands:
            if edge.data.is_empty() or state.sdfg.arrays[edge.data.data].dtype == dtypes.gpuStream_t:
                continue
            self.add_offsets(state, edge, host)
            users = Side.HOST
            if on_gpu:
                users = operand_users(node, state.sdfg.arrays[edge.data.data], connector, writes=kind == "writes")
            container = self.container(state.sdfg, edge.data.data, state)
            for side, accesses in ((Side.HOST, host), (Side.GPU, queued)):
                if side in users:
                    getattr(accesses, kind).add(container)
        if on_gpu and not queued.reads and not queued.writes:
            queued.writes.add(UNKNOWN)
        return host, queued

    def add_direct_copies(self, state: SDFGState, node: nodes.AccessNode, host: Accesses) -> None:
        """Reductions and casts between access nodes have no node of their own, so ``node`` stands for those around it."""
        for edge, source, target in access_node_edges(state, node):
            self.add_offsets(state, edge, host)
            host.reads.add(self.container(state.sdfg, source.data, state))
            host.writes.add(self.container(state.sdfg, target.data, state))

    def by_host(self, element: Any, state: SDFGState | None = None) -> Accesses:
        """Everything the host accesses in a node, block or SDFG, launches included."""
        if element not in self.host_accesses:
            self.host_accesses[element] = self.find_host_accesses(element, state)
        return self.host_accesses[element]

    def find_host_accesses(self, element: Any, state: SDFGState | None) -> Accesses:
        result = Accesses()
        if isinstance(element, nodes.NestedSDFG):
            result.add(self.by_host(element.sdfg))
            for edge in state.all_edges(element):
                self.add_offsets(state, edge, result)
            for value in element.symbol_mapping.values():
                result.add(
                    self.reads_of(symbolic.free_symbols_and_functions(value) | symbolic.arrays(value), state.sdfg)
                )
            return result
        if isinstance(element, nodes.Node):
            if is_gpu_stream_consumer(element, state.sdfg, state):
                result, self.queued[element] = self.node_accesses(state, element, on_gpu=True)
            elif isinstance(element, nodes.EntryNode):
                for edge in sdutil.dynamic_map_inputs(state, element):
                    result.reads.add(self.container(state.sdfg, edge.data.data, state))
                    self.add_offsets(state, edge, result)
                for child in children(state, element):
                    result.add(self.by_host(child, state))
            else:
                result, _ = self.node_accesses(state, element, on_gpu=False)
        elif isinstance(element, SDFGState):
            for node in children(element, None):
                result.add(self.by_host(node, element))
        elif isinstance(element, ContinueBlock):
            return self.control_code(enclosing_loops(element)[0])
        elif isinstance(element, ReturnBlock):
            return self.after_return(element.sdfg)
        elif isinstance(element, AbstractControlFlowRegion):
            result.add(self.control_code(element))
            for block in element.nodes():
                if not isinstance(block, (ContinueBlock, ReturnBlock)):
                    result.add(self.by_host(block))
            if not isinstance(element, ConditionalBlock):
                for edge in element.edges():
                    result.add(self.reads_of(edge.data.read_symbols(), element.sdfg))
        return result

    def after_return(self, sdfg: SDFG) -> Accesses:
        """The caller of the program may use any data once it returns."""
        return Accesses(writes=OrderedSet([UNKNOWN]) if sdfg is self.sdfg else OrderedSet())

    def uses_freed_memory(self, queue: Pending) -> bool:
        """Whether ``queue`` uses host memory that the program frees by itself, at the latest when it returns."""
        used = OrderedSet(c for node in queue for c in self.queued[node].reads | self.queued[node].writes)
        return any(owner.arrays[name].transient and is_freed(owner.arrays[name]) for owner, name in used - {UNKNOWN})

    def conflict(self, accesses: Accesses, pending: Pending) -> SyncScope | None:
        for node in pending:
            gpu = self.queued[node]
            if overlap(accesses.reads, gpu.writes) or overlap(accesses.writes, gpu.reads | gpu.writes):
                return SyncScope.STREAM
        return None

    # In which order

    def walk_scope(self, state: SDFGState, scope: nodes.EntryNode | None, queue: Pending) -> Pending:
        """Walks the nodes of ``state`` directly in ``scope`` once; returns what is queued after them."""
        waits = self.node_waits[(state, scope)] = []
        #: The nodes of the scope that added to the queue. The edges of a wait order it after them
        added: list[nodes.Node] = []
        inside = OrderedSet(children(state, scope))
        for node in sdutil.dfs_topological_sort(state):
            if node not in inside:
                continue
            host = self.by_host(node, state)
            # An earlier wait covers this node too, once an edge orders the two
            for wait in waits:
                if self.conflict(host, wait.queue):
                    wait.consumers.append(node)
            if self.conflict(host, queue):
                waits.append(NodeWait(queue, added, [node]))
                queue, added = OrderedSet(), []

            if node in self.queued:
                queue = queue | [node]
                added.append(node)
            elif not added and is_host_wait(node):
                queue = OrderedSet()
            elif isinstance(node, (nodes.EntryNode, nodes.NestedSDFG)):
                # Waits in there cover what came before the scope. Nodes of the scope may still run after them
                entering = OrderedSet() if added else queue
                if isinstance(node, nodes.NestedSDFG):
                    after = self.walk_sdfg(node.sdfg, entering)
                else:
                    after = self.repeat(lambda q, entry=node: self.walk_scope(state, entry, q), entering)
                if after != entering:
                    queue = queue | after if added else after
                    added.append(node)

        # The host memory in use may be freed when the scope ends
        if self.uses_freed_memory(queue):
            waits.append(NodeWait(queue, added, []))
            return OrderedSet()
        return queue


def is_freed(desc: data.Data) -> bool:
    """Whether the generated code frees the host memory of a transient before the program is closed."""
    return desc.storage not in GPU_RESIDENT_STORAGES and not desc.lifetime.outlives_sdfg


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
    for node in wait.after:
        state.add_nedge(last_node(state, node), sync, Memlet())
    for consumer in wait.consumers:
        state.add_nedge(sync, consumer, Memlet())
    if scope is not None and not wait.consumers:
        state.add_nedge(sync, state.exit_node(scope), Memlet())


def may_use_another_stream(node: nodes.Node, state: SDFGState) -> bool:
    """Whether ``node`` is a callback of the host that gets GPU memory without the stream. It may queue work elsewhere."""
    if not (isinstance(node, nodes.Tasklet) and node.side_effects) or has_stream_connector(node):
        return False
    return not is_devicelevel_gpu(state.sdfg, state, node) and any(
        not e.data.is_empty() and state.sdfg.arrays[e.data.data].storage == dtypes.StorageType.GPU_Global
        for e in state.all_edges(node)
    )


def add_device_wait(state: SDFGState, callback: nodes.Tasklet) -> None:
    warnings.warn(
        f'Callback "{callback.label}" accesses GPU memory but is not stream-aware, so a full device '
        "synchronization is emitted after it. To keep the work asynchronous, run it on the stream "
        "__dace_current_stream, which the code of a C++ tasklet can name.",
        UserWarning,
    )
    wait_for_device_after(state, callback, "gpu_callback_device_synchronization")


class InsertHostWaits(ppl.Pass):
    """Makes the host wait for queued GPU work before an access that conflicts with it, and before the program returns.
    It also waits for the whole device after a callback that may put work on another stream.

    Runs once, in the pipeline that wires the streams.
    """

    def depends_on(self) -> set[type[ppl.Pass] | ppl.Pass]:
        return {GPUStreamWiring}

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.States

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Returns the number of waits; ``None`` if there is none or the streams were wired before this pipeline."""
        callbacks = [
            (state, node)
            for node, state in sdfg.all_nodes_recursive()
            if may_use_another_stream(node, state)
            and not any(isinstance(after, Sync) and after.scope == SyncScope.DEVICE for after in state.successors(node))
        ]
        work = QueuedWork(sdfg) if pipeline_results.get(GPUStreamWiring.__name__) else None
        for state, callback in callbacks:
            add_device_wait(state, callback)
        count = len(callbacks)
        if work is None:
            return count or None
        for (state, scope), waits in work.node_waits.items():
            for wait in waits:
                add_node_wait(state, scope, wait)
                count += 1
        for region, waits in work.region_waits.items():
            count += add_region_waits(region, waits, lambda state, _: add_wait(state))
        return count or None
